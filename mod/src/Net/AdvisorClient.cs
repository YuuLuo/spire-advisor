using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Net.Security;
using System.Security.Authentication;
using System.Diagnostics;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;

namespace SpireAdvisor.Net;

/// <summary>An inference request for advisor_server.py: JSON header + OBS frame bytes.</summary>
public sealed class Request
{
    public JsonObject Header = new JsonObject();
    public byte[] Frame = Array.Empty<byte>();
    public long Serial;
}

/// <summary>
/// Asynchronous TCP client for advisor_server.py, owned by one background thread so the game's main thread
/// never blocks on network I/O. New requests supersede unsent older ones; dropped or refused connections
/// retry automatically and increment <see cref="ConnectGeneration"/> on every fresh handshake.
/// </summary>
public sealed class AdvisorClient : IDisposable
{
    private readonly string _host;
    private int _port;
    private readonly bool _cloud;
    private readonly string _token;
    private readonly string _tlsPin;
    private string? _sessionId;
    public long HandshakeLatencyMs { get; private set; }
    private readonly Thread _thread;
    private readonly object _lock = new object();
    private readonly AutoResetEvent _wake = new AutoResetEvent(false);
    private readonly AutoResetEvent _reconnectWake = new AutoResetEvent(false);
    private readonly CancellationTokenSource _disposeCts = new CancellationTokenSource();
    private TcpClient? _activeTcp;
    private Request? _pending;
    private JsonObject? _reply;
    private long _replySerial;
    private readonly Queue<Request> _controlQueue = new Queue<Request>();
    private readonly Queue<(long Serial, JsonObject Reply)> _controlReplies = new Queue<(long, JsonObject)>();
    private volatile JsonObject? _hello;
    private int _connectGeneration;
    private volatile bool _stop;
    private int _disposed;

    public volatile bool Connected;
    public int Port => Volatile.Read(ref _port);
    public int ConnectGeneration => Volatile.Read(ref _connectGeneration);
    public volatile string Status = "";
    public JsonObject? Hello
    {
        get => _hello;
        private set => _hello = value;
    }

    public bool MatchesEndpoint(string host, int port, bool cloud, string token, string tlsPin = "") =>
        _host == host && _port == port && _cloud == cloud && (!cloud || (_token == token && _tlsPin == tlsPin));

    public AdvisorClient(string host, int port, bool cloud = false, string token = "", string tlsPin = "")
    {
        _host = host;
        _port = port;
        _cloud = cloud;
        _token = token;
        _tlsPin = tlsPin ?? "";
        _thread = new Thread(Run) { IsBackground = true, Name = "SpireAdvisor.net" };
        _thread.Start();
    }

    public void Post(Request r)
    {
        if (_stop) return;
        lock (_lock)
        {
            _pending = r;
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    /// <summary>Queues a control request (list_models / select_model) that is never superseded by inference frames.</summary>
    public void PostControl(Request r)
    {
        if (_stop) return;
        lock (_lock)
        {
            if (_controlQueue.Count < 16)
            {
                _controlQueue.Enqueue(r);
            }
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    /// <summary>Updates the target port (e.g., when ManagedServer picks a fallback port) and reconnects immediately.</summary>
    public void SetPort(int port)
    {
        if (port is < 1 or > 65535) return;
        int prev = Interlocked.Exchange(ref _port, port);
        if (prev == port) return;
        TcpClient? tcp;
        lock (_lock)
        {
            tcp = _activeTcp;
        }
        try { tcp?.Close(); } catch { }
        WakeReconnect();
    }

    /// <summary>Signals the client to exit reconnect backoff early and attempt reconnecting immediately.</summary>
    public void WakeReconnect()
    {
        if (_stop) return;
        try { _reconnectWake.Set(); } catch (ObjectDisposedException) { }
    }

    /// <summary>The newest reply not taken yet, with the serial of its request.</summary>
    public JsonObject? TakeReply(out long serial)
    {
        lock (_lock)
        {
            JsonObject? r = _reply;
            serial = _replySerial;
            _reply = null;
            return r;
        }
    }

    /// <summary>Dequeues the next control reply (list_models / select_model), or null when empty.</summary>
    public JsonObject? TakeControlReply(out long serial)
    {
        lock (_lock)
        {
            if (_controlReplies.Count == 0)
            {
                serial = 0;
                return null;
            }
            var item = _controlReplies.Dequeue();
            serial = item.Serial;
            return item.Reply;
        }
    }

    private void Run()
    {
        while (!_stop)
        {
            try
            {
                int port = Volatile.Read(ref _port);
                if (string.IsNullOrWhiteSpace(_host) || port <= 0 || port > 65535)
                {
                    throw new InvalidDataException($"invalid server endpoint '{_host}:{port}'");
                }

                using TcpClient tcp = new TcpClient { NoDelay = true };
                lock (_lock)
                {
                    if (_stop) break;
                    _activeTcp = tcp;
                }
                try
                {
                    using CancellationTokenSource connectCts = CancellationTokenSource.CreateLinkedTokenSource(_disposeCts.Token);
                    connectCts.CancelAfter(5000);
                    tcp.ConnectAsync(_host.Trim(), port, connectCts.Token).AsTask().GetAwaiter().GetResult();

                    using NetworkStream network = tcp.GetStream();
                    network.ReadTimeout = 90000;
                    network.WriteTimeout = 10000;
                    using SslStream? tls = _cloud ? new SslStream(network, leaveInnerStreamOpen: true,
                        (_, certificate, _, errors) => CloudTlsTrust.Validate(_tlsPin, certificate, errors)) : null;
                    if (tls != null)
                    {
                        if (string.IsNullOrWhiteSpace(_token))
                            throw new AuthenticationException("cloud access token required");
                        using CancellationTokenSource tlsCts = CancellationTokenSource.CreateLinkedTokenSource(_disposeCts.Token);
                        tlsCts.CancelAfter(15000);
                        tls.AuthenticateAsClientAsync(new SslClientAuthenticationOptions
                        {
                            TargetHost = _host.Trim(),
                            EnabledSslProtocols = SslProtocols.Tls12 | SslProtocols.Tls13
                        }, tlsCts.Token).GetAwaiter().GetResult();
                    }
                    Stream s = tls != null ? tls : network;
                    s.ReadTimeout = 90000;
                    s.WriteTimeout = 10000;

                    JsonObject helloReq = new JsonObject
                    {
                        ["op"] = "hello",
                        ["client"] = "SpireAdvisor/" + Entry.Version,
                    };
                    if (_cloud)
                    {
                        helloReq["token"] = _token;
                        helloReq["resume"] = true;
                        if (!string.IsNullOrEmpty(_sessionId)) helloReq["session_id"] = _sessionId;
                    }
                    var timer = Stopwatch.StartNew();
                    JsonObject hello = Exchange(s, helloReq, Array.Empty<byte>());
                    HandshakeLatencyMs = timer.ElapsedMilliseconds;
                    if (_cloud && hello["ok"]?.GetValue<bool>() != true)
                        throw new AuthenticationException(hello["error"]?.GetValue<string>() == "authentication_failed"
                            ? "cloud authentication failed" : "cloud handshake rejected");
                    if (_cloud && hello["server"]?.GetValue<string>() != "advisor/1")
                        throw new InvalidDataException("unsupported cloud protocol");
                    if (_cloud) _sessionId = hello["session_id"]?.GetValue<string>();
                    string? serverTag = hello["server"] is JsonValue sv && sv.TryGetValue(out string? st) ? st : null;
                    if (string.IsNullOrEmpty(serverTag) || !serverTag.StartsWith("advisor/", StringComparison.OrdinalIgnoreCase))
                    {
                        throw new InvalidDataException($"unexpected non-advisor service on {_host}:{port}");
                    }

                    // Discard stale pre-connect inference and control requests so CheckReconnect() always
                    // applies Hello's reset_flags and re-syncs saved model selection cleanly.
                    lock (_lock)
                    {
                        _pending = null;
                        _reply = null;
                        _controlQueue.Clear();
                        _controlReplies.Clear();
                    }

                    // Publish Hello and Connected BEFORE incrementing ConnectGeneration (full memory barrier)
                    // so main-thread observers never see a new generation while Connected is still false.
                    Hello = hello;
                    Status = "";
                    Connected = true;
                    Interlocked.Increment(ref _connectGeneration);

                    while (!_stop)
                    {
                        Request? r = null;
                        bool isControl = false;
                        lock (_lock)
                        {
                            if (_controlQueue.Count > 0)
                            {
                                r = _controlQueue.Dequeue();
                                isControl = true;
                            }
                            else if (_pending != null)
                            {
                                r = _pending;
                                _pending = null;
                            }
                        }
                        if (r == null)
                        {
                            if (tcp.Client.Poll(0, SelectMode.SelectRead) && tcp.Client.Available == 0)
                            {
                                throw new IOException("server closed idle connection");
                            }
                            _wake.WaitOne(250);
                            continue;
                        }
                        JsonObject reply = Exchange(s, r.Header, r.Frame);
                        lock (_lock)
                        {
                            if (isControl)
                            {
                                _controlReplies.Enqueue((r.Serial, reply));
                            }
                            else
                            {
                                _reply = reply;
                                _replySerial = r.Serial;
                            }
                        }
                    }
                }
                finally
                {
                    lock (_lock)
                    {
                        if (ReferenceEquals(_activeTcp, tcp))
                        {
                            _activeTcp = null;
                        }
                    }
                }
            }
            catch (Exception e) when (e is IOException or SocketException or JsonException or InvalidDataException or ObjectDisposedException or OperationCanceledException or AuthenticationException)
            {
                Connected = false;
                if (_stop) break;
                Status = e is OperationCanceledException ? "connection timed out" : e.Message;
                WaitBackoff(3000);
            }
            catch (Exception e)
            {
                Connected = false;
                if (_stop) break;
                Log.Error("advisor client unexpected error: " + e);
                Status = e.Message;
                WaitBackoff(3000);
            }
        }
        Connected = false;
    }

    private void WaitBackoff(int ms)
    {
        if (_stop) return;
        try { _reconnectWake.WaitOne(ms); } catch (ObjectDisposedException) { }
    }

    private static JsonObject Exchange(Stream s, JsonObject header, byte[] frame)
    {
        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString());
        byte[] msg = new byte[8 + json.Length + frame.Length];
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(0, 4), (uint)(4 + json.Length + frame.Length));
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(4, 4), (uint)json.Length);
        json.CopyTo(msg, 8);
        frame.CopyTo(msg, 8 + json.Length);
        s.Write(msg);
        byte[] len = ReadExactly(s, 4);
        int n = (int)BinaryPrimitives.ReadUInt32LittleEndian(len);
        if (n <= 0 || n > 64 << 20)
        {
            throw new InvalidDataException("bad reply length " + n);
        }
        JsonNode? node = JsonNode.Parse(ReadExactly(s, n));
        return node as JsonObject ?? throw new InvalidDataException("reply is not a JSON object");
    }

    private static byte[] ReadExactly(Stream s, int n)
    {
        byte[] b = new byte[n];
        int got = 0;
        while (got < n)
        {
            int k = s.Read(b, got, n - got);
            if (k <= 0)
            {
                throw new IOException("server closed the connection");
            }
            got += k;
        }
        return b;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _stop = true;
        try { _disposeCts.Cancel(); } catch { }
        TcpClient? tcp;
        lock (_lock)
        {
            tcp = _activeTcp;
        }
        try { tcp?.Close(); } catch { }
        try { _wake.Set(); } catch { }
        try { _reconnectWake.Set(); } catch { }

        bool joined = false;
        try
        {
            if (Thread.CurrentThread != _thread && _thread.IsAlive)
            {
                joined = _thread.Join(2000);
            }
            else
            {
                joined = !_thread.IsAlive;
            }
        }
        catch { }

        if (joined)
        {
            try { _wake.Dispose(); } catch { }
            try { _reconnectWake.Dispose(); } catch { }
            try { _disposeCts.Dispose(); } catch { }
        }
    }
}
