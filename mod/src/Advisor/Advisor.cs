using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireAdvisor.Net;
using SpireAdvisor.Ui;
using SpireHost.Driver;

namespace SpireAdvisor.Advisor;

/// <summary>
/// Per-frame loop (SceneTree.process_frame): scan the game for a decision point, encode the public observation frame,
/// query the local inference server asynchronously, update the HUD + Top-K UI highlights, and optionally drive
/// watchable auto-play (F10). Runs on the main thread and never blocks on network I/O.
/// </summary>
public sealed class AdvisorLoop : IDisposable
{
    private readonly Config _cfg;
    private readonly string _configPath;
    private readonly FrameSource _frames;
    private readonly Scanner _scanner;
    private readonly AdvisorClient _client;
    private readonly ManagedServer? _server;
    private readonly Hud _hud;
    private readonly TopBarWinRate _topBarWinRate;
    private readonly SettingsPanel _settings;
    private readonly Highlighter _marks;
    private readonly AutoPlay _autoPlay;
    private readonly Key _highlightKey, _toggleKey, _detailKey, _assistKey, _autoplayKey, _settingsKey;
    private bool _highlightDown, _toggleDown, _detailDown, _assistDown, _autoplayDown, _settingsDown;
    private int _seenConnectGen = -1;
    private string _liveModelName = "";
    private string _liveModelFile = "";
    private int _liveModelVersion;
    private string _liveModelCharacter = "";
    private string _liveFrameCharacter = "";
    private string _liveSelectionMode = "auto";
    private string _liveSelectedModel = "auto";
    private string _autoSwitchError = "";
    private string _modelSwitchError = "";
    private readonly List<ModelOption> _availableModels = new List<ModelOption>();
    private long _controlSerial;
    private long _pendingSelectSerial;
    private bool _modelSwitching;
    private bool _autoPlayMismatchPaused;
    private int _rfMismatchStreak;
    private int _lastMismatchRf;
    private double _lastFrameMs;
    private CardSelectKind _shownSelKind;
    private readonly List<CardModel> _shownPicked = new List<CardModel>();
    private CardSelectBuilder? _shownSelection;
    private int _shownAutoIndex = -1;
    private readonly string _session = Guid.NewGuid().ToString("N").Substring(0, 8);
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private double _nextScan;

    // ---- the decision point on screen ----
    private ulong _lastHash;
    private ulong _lastLocalHash;
    private int _lastEpisode = -1;
    private int _step;
    private int _autoSteps;
    private bool _skipNextStepIncrement;
    private long _serial;
    private long _shownSerial = -1;
    private readonly List<LegalAction> _shownActions = new List<LegalAction>();
    private readonly List<string> _shownLabels = new List<string>();
    private DecisionKind _shownKind;
    private ScanState _shownState;
    private bool _shownIsMultiplayer;
    private bool _shownIsTeammateView;
    private int _shownPlayerCount = 1;
    private string _shownTargetName = "";
    private bool _shownCoopVisionLinked;
    private ulong _shownTargetNetId;
    private string _contextLine = "";
    private JsonObject? _reply;
    private double? _runPwin;
    private double _encodeMs;

    // ---- the previous ASKED decision, until the action taken there is known ----
    private readonly List<LegalAction> _asked = new List<LegalAction>();
    private readonly List<string> _askedLabels = new List<string>();
    private DecisionKind _askedKind;
    private CardSelectBuilder? _askedSelection;
    private int[] _askedPicked = Array.Empty<int>();
    private bool _askedOpen;
    private int _prevAction = -1;
    private JsonObject? _askedReply;

    private string _lastError = "";
    private string _serverError = "";
    private string _autoPlayWarning = "";

    // ---- simultaneous dual-player companion advice (multiplayer Dual mode) ----
    private long _compSerial;
    private long _compShownSerial = -1;
    private ulong _compLastHash;
    private ulong _compTargetNetId;
    private string _compTargetName = "";
    private string _compTargetChar = "";
    private string _compModelChar = "";
    private string _compContextLine = "";
    private bool _compLinked;
    private DecisionKind _compKind;
    private ScanState _compState = ScanState.NoRun;
    private string _compBusyNote = "";
    private readonly List<string> _compLabels = new List<string>();
    private JsonObject? _compReply;
    private double? _compPwin;
    private double? _compTotalMs;
    private double _compEncodeMs;
    private double _compLastValidMs;

    /// <summary>The current ASK decision with its reply, for assist / auto-play (null otherwise).</summary>
    public Decision? AskDecision { get; private set; }

    public JsonObject? AskReply => _shownState == ScanState.Ask && _shownSerial == _serial ? _reply : null;

    public ScanResult? LastScan { get; private set; }

    /// <summary>Incremented on every scanner Step() so AutoPlay never double-fires on a stale LastScan.</summary>
    public long ScanGeneration { get; private set; }

    /// <summary>Active run context for read-only Harmony trackers (e.g. DrawKnowledgeTracker).</summary>
    public RunContext? CurrentRunContext => _scanner.EnsureRunContext();

    /// <summary>Content hash of the most recently encoded decision frame (changes on every distinct game state).</summary>
    public ulong DecisionHash => _lastHash;

    public void RequestImmediateScan() => _nextScan = 0;

    public AdvisorLoop(Config cfg, string configPath, FrameSource frames, Node root, ManagedServer? server = null)
    {
        _cfg = cfg;
        _configPath = configPath;
        _frames = frames;
        _server = server;
        _scanner = new Scanner(frames);
        _autoPlay = new AutoPlay(cfg);
        RefreshBackgroundGuard();
        _client = new AdvisorClient(cfg.ServerHost, cfg.ServerPort);
        _highlightKey = ParseKeyOrDefault(cfg.HighlightKey, Key.F6);
        _detailKey = ParseKeyOrDefault(cfg.DetailKey, Key.F7);
        _toggleKey = ParseKeyOrDefault(cfg.ToggleKey, Key.F8);
        _assistKey = ParseKeyOrDefault(cfg.AssistKey, Key.F9);
        _autoplayKey = ParseKeyOrDefault(cfg.AutoplayKey, Key.F10);
        _settingsKey = ParseKeyOrDefault(cfg.SettingsKey, Key.F11);
        _hud = new Hud(root, cfg.HudScale, new Vector2(cfg.HudX, cfg.HudY), cfg.StartVisible, cfg.StartDetailed, cfg.DualLayoutHorizontal);
        _hud.SetKeysHint(cfg.DetailKey, cfg.ToggleKey, cfg.SettingsKey);
        _hud.LayoutToggled = horiz =>
        {
            _cfg.DualLayoutHorizontal = horiz;
            _cfg.Save(_configPath);
            Render();
            RenderCompanion();
        };
        _topBarWinRate = new TopBarWinRate(cfg.ShowTopbarWinrate);
        _marks = new Highlighter(root, cfg.HudScale) { Enabled = cfg.HighlightEnabled };
        _settings = new SettingsPanel(
            root,
            cfg,
            configPath,
            cfg.HudScale,
            () => _autoPlay.Enabled,
            en =>
            {
                if (en && IsInMultiplayerRun())
                {
                    _autoPlay.Enabled = false;
                    _autoPlay.ResetPending();
                    _autoPlayWarning = Labels.Chinese ? "多人对局已禁用自动爬塔" : "Auto-Play is disabled in multiplayer";
                    RefreshBackgroundGuard();
                    _settings?.RefreshFromConfig();
                    UpdateHeaderModel();
                    ConnectionStatus(null);
                    Render();
                    return;
                }
                if (_autoPlay.Enabled != en)
                {
                    _autoPlay.Enabled = en;
                    _autoPlay.ResetPending();
                    _autoPlayWarning = "";
                    _autoPlayMismatchPaused = en && IsSevereCharacterMismatch();
                    RefreshBackgroundGuard();
                    Log.Info("settings auto-play -> " + (en ? "ON" : "OFF") + (_autoPlayMismatchPaused ? " (paused: mismatch)" : ""));
                    UpdateHeaderModel();
                    UpdateMismatchWarning();
                    ConnectionStatus(null);
                }
            },
            server);
        _autoPlay.OnAutoPaused = msg =>
        {
            _autoPlayWarning = msg;
            RefreshBackgroundGuard();
            _settings.RefreshFromConfig();
            ConnectionStatus(null);
            Render();
        };
        _settings.Changed = () =>
        {
            _autoPlay.ApplyConfig(_cfg);
            _marks.Enabled = _cfg.HighlightEnabled;
            _topBarWinRate.Enabled = _cfg.ShowTopbarWinrate;
            _topBarWinRate.Sync(IsInActiveRun());
            _lastMarked = -1;
            RefreshBackgroundGuard();
            Render();
        };
        _settings.Closed = () =>
        {
            _lastMarked = -1;
            _nextScan = 0;
        };
        _settings.SelectModelRequested = RequestSelectModel;
        _settings.RefreshModelsRequested = () => RequestListModels(refresh: true);
        SyncSettingsModelState();
        _hud.OpenSettings = () => _settings.Toggle();
        _hud.Moved = p =>
        {
            _cfg.HudX = p.X;
            _cfg.HudY = p.Y;
            _cfg.Save(_configPath);
        };
    }

    public void Dispose()
    {
        try { _topBarWinRate.Dispose(); } catch { }
        try { _client.Dispose(); } catch { }
    }

    private bool IsInActiveRun()
    {
        RunManager? rm = RunManager.Instance;
        if (rm == null || !rm.IsInProgress)
        {
            return false;
        }
        RunState? state = rm.DebugOnlyGetState();
        return state != null && state.Players.Count >= 1;
    }

    private bool IsInMultiplayerRun()
    {
        RunManager? rm = RunManager.Instance;
        if (rm == null || !rm.IsInProgress)
        {
            return false;
        }
        RunState? state = rm.DebugOnlyGetState();
        return state != null && state.Players.Count > 1;
    }

    private void RefreshBackgroundGuard()
    {
        BackgroundGuard.SetActive(_cfg.BackgroundKeepAlive && _autoPlay.Enabled);
    }

    private static Key ParseKeyOrDefault(string? name, Key fallback) =>
        !string.IsNullOrWhiteSpace(name) && Enum.TryParse(name, true, out Key k) ? k : fallback;

    /// <summary>Applies one recommended action through the game's UI entry points.</summary>
    public Action<Decision, int>? Assist;

    private bool _firstFrame = true;

    public void OnFrame()
    {
        bool didStep = false;
        try
        {
            if (_firstFrame)
            {
                _firstFrame = false;
                Log.Info("first frame");
            }
            double now = _clock.Elapsed.TotalMilliseconds;
            Keys();
            CheckReconnect();
            PollControlReplies();
            PollReply();
            PollCompanionReply();
            if (!_client.Connected && _runPwin.HasValue)
            {
                _runPwin = null;
                _topBarWinRate.SetWinRate(null);
            }
            if (IsInMultiplayerRun() && _autoPlay.Enabled)
            {
                _autoPlay.Enabled = false;
                _autoPlay.ResetPending();
                RefreshBackgroundGuard();
                _settings.RefreshFromConfig();
                UpdateHeaderModel();
            }
            _topBarWinRate.Sync(IsInActiveRun());
            if (now >= _nextScan)
            {
                _nextScan = now + _cfg.ScanIntervalMs;
                Step(now);
                didStep = true;
            }
            if (_settings.Visible)
            {
                if (_lastMarked >= 0)
                {
                    _marks.Clear();
                    _lastMarked = -1;
                }
            }
            else
            {
                RefreshMarks(now);
                _marks.Update((now - _lastFrameMs) / 1000.0);
            }
            _lastFrameMs = now;
            _settings.Tick(now);
            bool mismatchPaused = _autoPlay.Enabled && IsSevereCharacterMismatch();
            if (mismatchPaused != _autoPlayMismatchPaused)
            {
                _autoPlayMismatchPaused = mismatchPaused;
                if (mismatchPaused)
                {
                    Log.Warn($"autoplay paused due to character/model mismatch (run={CurrentRunCharacterId()}, model={_liveModelCharacter}, file={_liveModelFile})");
                }
                else if (_autoPlay.Enabled)
                {
                    Log.Info($"autoplay resumed after character/model match (run={CurrentRunCharacterId()}, model={_liveModelCharacter}, file={_liveModelFile})");
                }
                UpdateHeaderModel();
                UpdateMismatchWarning();
                ConnectionStatus(null);
            }
            _autoPlay.Tick(this, now, paused: _settings.Visible || mismatchPaused || _modelSwitching);
            if (didStep)
            {
                _lastError = "";
            }
        }
        catch (Exception e)
        {
            string msg = e.GetType().Name + ": " + e.Message;
            if (msg != _lastError)
            {
                _lastError = msg;
                Log.Error("advisor loop: " + e);
            }
            _hud.SetStatus((Labels.Chinese ? "内部错误（已记录日志）: " : "internal error (logged): ") + msg);
        }
    }

    private bool ApplyResetFlags(int flags)
    {
        if (!_frames.SetResetFlags(flags))
        {
            return false;
        }
        _lastHash = 0;
        _reply = null;
        _askedOpen = false;
        _prevAction = -1;
        _nextScan = 0;
        Log.Info($"encoder reset_flags -> {flags} (known_draw={_frames.Encoder.Options.KnownDrawPositions}, structured_refs={_frames.Encoder.Options.StructuredRefs}, public_inputs_v2={_frames.Encoder.Options.PublicInputsV2}, calc3_bits=0x{((flags >> 14) & 0x3FF):X3}, calc4={_frames.Encoder.Options.Calc4Truth}, calc5={_frames.Encoder.Options.Calc5Truth}, calc6={_frames.Encoder.Options.Calc6Truth})");
        return true;
    }

    private void CheckReconnect()
    {
        if (!_client.Connected)
        {
            return;
        }
        int cgen = _client.ConnectGeneration;
        if (cgen == _seenConnectGen)
        {
            return;
        }
        _seenConnectGen = cgen;
        _rfMismatchStreak = 0;
        _lastMismatchRf = 0;
        _modelSwitching = false;
        _modelSwitchError = "";
        _liveModelName = "";
        _liveModelFile = "";
        _liveModelVersion = 0;
        _liveModelCharacter = "";
        _liveFrameCharacter = "";
        _autoSwitchError = "";
        if (_client.Hello != null)
        {
            ApplyModelMetaFromReply(_client.Hello, isFullHello: true);
        }
        if (_client.Hello?["model"]?["tokenizer"]?["reset_flags"] is JsonValue hrf && hrf.TryGetValue(out int helloRf))
        {
            ApplyResetFlags(helloRf);
        }
        // Force immediate re-query of the current decision point after a fresh connection or server restart
        // without double-incrementing _step for the same decision.
        bool hadAskDecision = _shownState == ScanState.Ask && (_lastHash != 0 || _step > 0);
        if (hadAskDecision)
        {
            _skipNextStepIncrement = true;
        }
        _lastHash = 0;
        _reply = null;
        _serverError = "";
        _askedOpen = false;
        _prevAction = -1;
        _nextScan = 0;

        // Re-apply persisted manual model selection automatically on fresh server connection.
        string wanted = (_cfg.SelectedModel ?? "auto").Trim();
        if (!string.IsNullOrEmpty(wanted)
            && !string.Equals(wanted, "auto", StringComparison.OrdinalIgnoreCase)
            && (!string.Equals(_liveSelectionMode, "manual", StringComparison.OrdinalIgnoreCase)
                || (!string.Equals(_liveModelFile, wanted, StringComparison.OrdinalIgnoreCase)
                    && !string.Equals(_liveSelectedModel, wanted, StringComparison.OrdinalIgnoreCase))))
        {
            RequestSelectModel(wanted);
        }
        else
        {
            SyncSettingsModelState();
            UpdateHeaderModel();
            UpdateMismatchWarning();
        }
    }

    private string CurrentRunCharacterId()
    {
        if (_shownState is ScanState.NoRun or ScanState.Multiplayer)
        {
            return "";
        }
        try
        {
            Player? target = LastScan?.TargetPlayer;
            if (target?.Character?.Id != null)
            {
                return Labels.NormalizeCharacterId(target.Character.Id.Entry);
            }
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run != null && run.Players.Count > 0)
            {
                Player p = LocalContext.GetMe(run) ?? run.Players[0];
                if (p?.Character?.Id != null)
                {
                    return Labels.NormalizeCharacterId(p.Character.Id.Entry);
                }
            }
        }
        catch { }
        return _liveFrameCharacter;
    }

    private void RequestListModels(bool refresh)
    {
        if (!_client.Connected)
        {
            PopulateLocalFallbackModels();
            SyncSettingsModelState();
            return;
        }
        Request req = new Request { Serial = ++_controlSerial };
        req.Header["op"] = "list_models";
        req.Header["refresh"] = refresh;
        _client.PostControl(req);
    }

    private void RequestSelectModel(string target)
    {
        string normalized = string.IsNullOrWhiteSpace(target) ? "auto" : target.Trim();
        _cfg.SelectedModel = normalized;
        _modelSwitchError = "";
        if (!_client.Connected)
        {
            SyncSettingsModelState();
            return;
        }
        _modelSwitching = true;
        Request req = new Request { Serial = ++_controlSerial };
        _pendingSelectSerial = req.Serial;
        req.Header["op"] = "select_model";
        req.Header["model"] = normalized;
        if (string.Equals(normalized, "auto", StringComparison.OrdinalIgnoreCase))
        {
            string runChar = CurrentRunCharacterId();
            if (!string.IsNullOrEmpty(runChar))
            {
                req.Header["character"] = runChar;
            }
        }
        _client.PostControl(req);
        Log.Info($"requesting model switch -> {normalized}");
        SyncSettingsModelState();
        UpdateMismatchWarning();
        ConnectionStatus(null);
        Render();
    }

    private void PopulateLocalFallbackModels()
    {
        if (_server == null)
        {
            return;
        }
        List<string> files = _server.ScanLocalModelFiles();
        _availableModels.Clear();
        for (int i = 0; i < files.Count; i++)
        {
            string f = files[i];
            bool active = !string.IsNullOrEmpty(_liveModelFile) && string.Equals(f, _liveModelFile, StringComparison.OrdinalIgnoreCase);
            _availableModels.Add(new ModelOption(f, GuessCharFromFileName(f), active, false));
        }
    }

    private static string GuessCharFromFileName(string name)
    {
        string low = (name ?? "").ToLowerInvariant();
        if (low.Contains("defect") || low.Contains("robot") || low.Contains("故障") || low.Contains("机器人")) return "DEFECT";
        if (low.Contains("ironclad") || low.Contains("warrior") || low.Contains("铁甲") || low.Contains("战士")) return "IRONCLAD";
        if (low.Contains("fool") || low.Contains("愚者")) return "FOOL";
        if (low.Contains("regent") || low.Contains("储君")) return "REGENT";
        if (low.Contains("necrobinder") || low.Contains("necro") || low.Contains("亡灵") || low.Contains("契约师")) return "NECROBINDER";
        if (low.Contains("silent") || low.Contains("静默") || low.Contains("猎手")) return "SILENT";
        return "";
    }

    private void ApplyModelMetaFromReply(JsonObject reply, bool isFullHello)
    {
        if (reply["model"] is JsonObject mo)
        {
            string? name = (string?)mo["name"];
            if (!string.IsNullOrEmpty(name)) _liveModelName = name;
            string? file = (string?)mo["file"];
            if (!string.IsNullOrEmpty(file)) _liveModelFile = file;
            string? ch = (string?)mo["character"];
            if (!string.IsNullOrEmpty(ch)) _liveModelCharacter = Labels.NormalizeCharacterId(ch);
            else if (isFullHello) _liveModelCharacter = "";
            if (mo["version"] is JsonValue mv && mv.TryGetValue(out int mvi))
            {
                _liveModelVersion = mvi;
            }
        }
        else if (reply["model"] is JsonValue rmn && rmn.TryGetValue(out string? rmName) && !string.IsNullOrEmpty(rmName))
        {
            _liveModelName = rmName;
        }
        if (reply["version"] is JsonValue rmv && rmv.TryGetValue(out int rmVer))
        {
            _liveModelVersion = rmVer;
        }
        if (reply["model_file"] is JsonValue mf && mf.TryGetValue(out string? mfStr) && !string.IsNullOrEmpty(mfStr))
        {
            _liveModelFile = mfStr;
        }
        if (reply.ContainsKey("model_character"))
        {
            string? mc = reply["model_character"] is JsonValue mcv && mcv.TryGetValue(out string? mcs) ? mcs : null;
            _liveModelCharacter = string.IsNullOrEmpty(mc) ? "" : Labels.NormalizeCharacterId(mc);
        }
        if (reply.ContainsKey("frame_character"))
        {
            string? fc = reply["frame_character"] is JsonValue fcv && fcv.TryGetValue(out string? fcs) ? fcs : null;
            if (!string.IsNullOrEmpty(fc))
            {
                _liveFrameCharacter = Labels.NormalizeCharacterId(fc);
            }
        }
        if (reply["selection_mode"] is JsonValue smv && smv.TryGetValue(out string? smStr) && !string.IsNullOrEmpty(smStr))
        {
            _liveSelectionMode = smStr;
        }
        if (reply["selected_model"] is JsonValue selV && selV.TryGetValue(out string? selStr) && !string.IsNullOrEmpty(selStr))
        {
            _liveSelectedModel = selStr;
        }
        if (reply.ContainsKey("auto_switch_error"))
        {
            string? err = reply["auto_switch_error"] is JsonValue ev && ev.TryGetValue(out string? es) ? es : null;
            _autoSwitchError = err ?? "";
        }
        if (reply["available_models"] is JsonArray arr)
        {
            _availableModels.Clear();
            for (int i = 0; i < arr.Count; i++)
            {
                if (arr[i] is not JsonObject item) continue;
                string file = (string?)item["file"] ?? "";
                if (string.IsNullOrEmpty(file)) continue;
                string id = (string?)item["id"] ?? file;
                string ch = item["character"] is JsonValue cv && cv.TryGetValue(out string? cs) && !string.IsNullOrEmpty(cs)
                    ? Labels.NormalizeCharacterId(cs)
                    : "";
                bool active = item["active"]?.GetValue<bool>() == true;
                bool failed = item["failed"]?.GetValue<bool>() == true;
                _availableModels.Add(new ModelOption(file, ch, active, failed, id));
            }
        }
        else if (!string.IsNullOrEmpty(_liveModelFile) && _availableModels.Count > 0)
        {
            // Keep Active indicator synced after infer auto-switches even before list_models runs.
            for (int i = 0; i < _availableModels.Count; i++)
            {
                ModelOption cur = _availableModels[i];
                bool act = string.Equals(cur.File, _liveModelFile, StringComparison.OrdinalIgnoreCase)
                    || string.Equals(cur.Id, _liveSelectedModel, StringComparison.OrdinalIgnoreCase);
                if (cur.Active != act)
                {
                    _availableModels[i] = new ModelOption(cur.File, cur.Character, act, cur.Failed, cur.Id);
                }
            }
        }
    }

    private void PollControlReplies()
    {
        while (true)
        {
            JsonObject? reply = _client.TakeControlReply(out long cserial);
            if (reply == null)
            {
                return;
            }
            if (reply["ok"]?.GetValue<bool>() != true)
            {
                string err = (string?)reply["error"] ?? "unknown error";
                Log.Warn($"control request #{cserial} failed: {err}");
                if (cserial == _pendingSelectSerial)
                {
                    _modelSwitching = false;
                    _modelSwitchError = err;
                }
                else if (_availableModels.Count == 0)
                {
                    PopulateLocalFallbackModels();
                }
                SyncSettingsModelState();
                UpdateMismatchWarning();
                ConnectionStatus(null);
                continue;
            }
            string op = (string?)reply["op"] ?? "";
            ApplyModelMetaFromReply(reply, isFullHello: op == "select_model");
            if (op == "select_model" || cserial == _pendingSelectSerial)
            {
                _modelSwitching = false;
                _modelSwitchError = "";
                _serverError = "";
                _rfMismatchStreak = 0;
                _lastMismatchRf = 0;
                if (reply["reset_flags"] is JsonValue rfv && rfv.TryGetValue(out int rf))
                {
                    ApplyResetFlags(rf);
                }
                else if (reply["model"]?["tokenizer"]?["reset_flags"] is JsonValue mrf && mrf.TryGetValue(out int mrfVal))
                {
                    ApplyResetFlags(mrfVal);
                }
                if (_shownState == ScanState.Ask && (_lastHash != 0 || _step > 0))
                {
                    _skipNextStepIncrement = true;
                }
                _lastHash = 0;
                _reply = null;
                _runPwin = null;
                _topBarWinRate.SetWinRate(null);
                _askedOpen = false;
                _prevAction = -1;
                _nextScan = 0;
                Log.Info($"model switched -> file={_liveModelFile} char={_liveModelCharacter} mode={_liveSelectionMode} rf={_frames.CurrentResetFlags}");
            }
            SyncSettingsModelState();
            UpdateHeaderModel();
            UpdateMismatchWarning();
            ConnectionStatus(null);
            Render();
        }
    }

    private bool IsSevereCharacterMismatch()
    {
        if (!string.IsNullOrEmpty(_modelSwitchError))
        {
            return true;
        }
        if (!_client.Connected)
        {
            return false;
        }
        string runChar = CurrentRunCharacterId();
        string modelChar = _liveModelCharacter;
        return !string.IsNullOrEmpty(runChar)
            && !string.IsNullOrEmpty(modelChar)
            && !string.Equals(runChar, modelChar, StringComparison.OrdinalIgnoreCase);
    }

    private string? BuildMismatchWarning(out bool severe)
    {
        severe = false;
        bool zh = Labels.Chinese;
        string pausedNote = _autoPlay.Enabled
            ? (zh ? "（自动爬塔已暂停）" : " (Auto-Play paused)")
            : "";
        if (!string.IsNullOrEmpty(_modelSwitchError))
        {
            severe = true;
            return (zh ? $"⚠ 切换模型失败：{_modelSwitchError}" : $"⚠ Model switch failed: {_modelSwitchError}") + pausedNote;
        }
        if (!_client.Connected)
        {
            return null;
        }
        string runChar = CurrentRunCharacterId();
        string modelChar = _liveModelCharacter;
        if (!string.IsNullOrEmpty(runChar) && !string.IsNullOrEmpty(modelChar)
            && !string.Equals(runChar, modelChar, StringComparison.OrdinalIgnoreCase))
        {
            severe = true;
            string runName = Labels.CharacterName(runChar);
            string modelName = Labels.CharacterName(modelChar);
            string fileNote = string.IsNullOrEmpty(_liveModelFile) ? _liveModelName : _liveModelFile;
            if (string.Equals(_liveSelectionMode, "manual", StringComparison.OrdinalIgnoreCase))
            {
                return (zh
                    ? $"⚠ 角色与模型不匹配：当前【{runName}】，已手动固定【{modelName}】模型（{fileNote}）— 请按 {_cfg.SettingsKey} 切回自动或更换模型"
                    : $"⚠ Character/model mismatch: playing [{runName}] with pinned [{modelName}] model ({fileNote}) — press {_cfg.SettingsKey} to switch or restore Auto") + pausedNote;
            }
            if (!string.IsNullOrEmpty(_autoSwitchError))
            {
                return (zh
                    ? $"⚠ 自动切换【{runName}】模型失败：{_autoSwitchError}（当前仍使用【{modelName}】模型）"
                    : $"⚠ Auto-switch for [{runName}] failed: {_autoSwitchError} (still using [{modelName}] model)") + pausedNote;
            }
            return (zh
                ? $"⚠ 角色与模型不匹配：当前【{runName}】，模型目录未找到对应权重，当前使用【{modelName}】模型 — 请放入对应 .pt 或按 {_cfg.SettingsKey} 手动切换"
                : $"⚠ Character/model mismatch: playing [{runName}], no matching .pt in models/ (using [{modelName}] model) — add {runName} .pt or press {_cfg.SettingsKey}") + pausedNote;
        }
        if (!string.IsNullOrEmpty(_autoSwitchError) && !string.IsNullOrEmpty(runChar))
        {
            severe = false;
            return zh
                ? $"⚠ 自动切换模型异常：{_autoSwitchError}"
                : $"⚠ Auto-switch warning: {_autoSwitchError}";
        }
        return null;
    }

    private void UpdateMismatchWarning()
    {
        string? warn = BuildMismatchWarning(out bool severe);
        _hud.SetWarning(warn, severe);
        SyncSettingsModelState(warn, severe);
    }

    private void SyncSettingsModelState()
    {
        string? warn = BuildMismatchWarning(out bool severe);
        SyncSettingsModelState(warn, severe);
    }

    private void SyncSettingsModelState(string? warn, bool severe)
    {
        if (!_client.Connected && _availableModels.Count == 0)
        {
            PopulateLocalFallbackModels();
        }
        string mode = _client.Connected
            ? _liveSelectionMode
            : (string.Equals(_cfg.SelectedModel, "auto", StringComparison.OrdinalIgnoreCase) ? "auto" : "manual");
        string selected = _client.Connected ? _liveSelectedModel : (_cfg.SelectedModel ?? "auto");
        _settings.SetModelState(
            _availableModels,
            mode,
            selected,
            _client.Connected ? (string.IsNullOrEmpty(_liveModelFile) ? _liveModelName : _liveModelFile) : "",
            _liveModelCharacter,
            CurrentRunCharacterId(),
            _modelSwitching,
            warn,
            severe);
    }

    private void Keys()
    {
        bool h = Input.IsKeyPressed(_highlightKey);
        bool d = Input.IsKeyPressed(_detailKey);
        bool t = Input.IsKeyPressed(_toggleKey);
        bool a = Input.IsKeyPressed(_assistKey);
        bool ap = Input.IsKeyPressed(_autoplayKey);
        bool st = Input.IsKeyPressed(_settingsKey);
        bool modHeld = Input.IsKeyPressed(Key.Shift) || Input.IsKeyPressed(Key.Ctrl) || Input.IsKeyPressed(Key.Alt);

        if (h && !_highlightDown)
        {
            _marks.Enabled = !_marks.Enabled;
            _cfg.HighlightEnabled = _marks.Enabled;
            _cfg.Save(_configPath);
            _lastMarked = -1;
            _settings.RefreshFromConfig();
            Render();
        }
        if (t && !_toggleDown)
        {
            _hud.Toggle();
            Render();
        }
        if (d && !_detailDown)
        {
            _hud.ToggleDetail();
            Render();
            if (_scanner.TargetMode == AdvisorTargetMode.Dual && IsInMultiplayerRun())
            {
                RenderCompanion();
            }
        }
        if (a && !_assistDown && _cfg.AssistClickEnabled)
        {
            AssistTop();
        }
        if (ap && !_autoplayDown && !modHeld)
        {
            if (IsInMultiplayerRun())
            {
                bool yieldToCoopVision = CoopVisionBridge.IsInstalled
                    && _autoplayKey == ParseKeyOrDefault(CoopVisionBridge.ToggleHotkey, Key.F10);
                if (_autoPlay.Enabled)
                {
                    _autoPlay.Enabled = false;
                    _autoPlay.ResetPending();
                    RefreshBackgroundGuard();
                    _settings.RefreshFromConfig();
                }
                if (!yieldToCoopVision)
                {
                    _autoPlayWarning = Labels.Chinese ? "多人对局已禁用自动爬塔" : "Auto-Play is disabled in multiplayer";
                    ConnectionStatus(null);
                    Render();
                }
            }
            else
            {
                _autoPlay.Enabled = !_autoPlay.Enabled;
                _autoPlay.ResetPending();
                _autoPlayWarning = "";
                _autoPlayMismatchPaused = _autoPlay.Enabled && IsSevereCharacterMismatch();
                RefreshBackgroundGuard();
                Log.Info("hotkey auto-play -> " + (_autoPlay.Enabled ? "ON" : "OFF") + (_autoPlayMismatchPaused ? " (paused: mismatch)" : ""));
                _settings.RefreshFromConfig();
                ConnectionStatus(null);
                Render();
            }
        }
        if (st && !_settingsDown)
        {
            _settings.Toggle();
        }

        _highlightDown = h;
        _detailDown = d;
        _toggleDown = t;
        _assistDown = a;
        _autoplayDown = ap;
        _settingsDown = st;
    }

    /// <summary>Applies the recommended action of the current decision (only when assist_click_enabled is true).</summary>
    public bool AssistTop()
    {
        JsonObject? reply = AskReply;
        Decision? d = AskDecision;
        if (reply == null || d == null || Assist == null)
        {
            return false;
        }
        if (reply["actions"] is not JsonArray acts || acts.Count == 0 || acts[0]?["row"] is not JsonValue rv || !rv.TryGetValue(out int row))
        {
            return false;
        }
        if (row < 0 || row >= d.Actions.Count)
        {
            return false;
        }
        Assist(d, row);
        return true;
    }

    private void ResetRunState()
    {
        AskDecision = null;
        _lastHash = 0;
        _lastLocalHash = 0;
        _shownSerial = -1;
        _reply = null;
        _runPwin = null;
        _topBarWinRate.SetWinRate(null);
        _shownActions.Clear();
        _shownLabels.Clear();
        _shownPicked.Clear();
        _shownSelection = null;
        _shownAutoIndex = -1;
        _shownIsMultiplayer = false;
        _shownIsTeammateView = false;
        _shownPlayerCount = 1;
        _shownTargetName = "";
        _shownCoopVisionLinked = false;
        _shownTargetNetId = 0;
        _ranked.Clear();
        _lastMarked = -1;
        _asked.Clear();
        _askedLabels.Clear();
        _askedOpen = false;
        _askedSelection = null;
        _askedReply = null;
        _prevAction = -1;
        _step = 0;
        _autoSteps = 0;
        _skipNextStepIncrement = false;
        _serverError = "";
        _liveFrameCharacter = "";
        _rfMismatchStreak = 0;
        _lastMismatchRf = 0;
        InputLog.Events.Clear();
        ClearCompanionState();
    }

    private void ClearCompanionState()
    {
        _client.ClearCompanion();
        _compShownSerial = -1;
        _compLastHash = 0;
        _compTargetNetId = 0;
        _compTargetName = "";
        _compTargetChar = "";
        _compModelChar = "";
        _compContextLine = "";
        _compLinked = false;
        _compState = ScanState.NoRun;
        _compBusyNote = "";
        _compLabels.Clear();
        _compReply = null;
        _compPwin = null;
        _compTotalMs = null;
        _compEncodeMs = 0;
        _compLastValidMs = 0;
        _hud.SetCompanionVisible(false);
    }

    private void Step(double nowMs)
    {
        ScanGeneration++;
        ScanResult r = _scanner.Scan();
        LastScan = r;
        if (r.State is ScanState.NoRun or ScanState.Multiplayer)
        {
            ResetRunState();
            _shownState = r.State;
            if (r.State == ScanState.Multiplayer)
            {
                _hud.SetStatus(Labels.Chinese ? "多人对局：暂不支持" : "multiplayer run: not supported");
                _hud.SetQuickActions(null);
            }
            else if (!_client.Connected)
            {
                ConnectionStatus(null);
            }
            else
            {
                UpdateHeaderModel();
                string readyText = Labels.Chinese ? "本地 AI 已就绪 · 等待对局开始" : "AI server ready · waiting for a run";
                _hud.SetStatus(!string.IsNullOrEmpty(_autoPlayWarning) ? _autoPlayWarning : readyText);
                _hud.SetQuickActions(null);
            }
            _hud.SetContext("");
            _hud.ClearRows();
            _hud.SetMetrics(null, null, null, null, null);
            _marks.Clear();
            UpdateMismatchWarning();
            return;
        }
        if (r.State == ScanState.Busy)
        {
            ulong prevTargetNetId = _shownTargetNetId;
            bool prevTeammateView = _shownIsTeammateView;
            _shownIsMultiplayer = r.IsMultiplayer;
            _shownPlayerCount = r.PlayerCount;
            _shownIsTeammateView = r.IsTeammateView;
            _shownTargetName = r.TargetName;
            _shownCoopVisionLinked = r.CoopVisionLinked;
            _shownTargetNetId = r.IsMultiplayer ? (r.TargetPlayer?.NetId ?? 0UL) : 0UL;
            AskDecision = null;
            _marks.Clear();
            _lastMarked = -1;
            if (r.IsTeammateView != prevTeammateView || (r.IsTeammateView && prevTargetNetId != _shownTargetNetId))
            {
                _hud.SetContext(TargetPrefix());
                _hud.ClearRows();
                _lastHash = 0;
            }
            ConnectionStatus(Labels.Chinese ? "等待中 · " + BusyText(r.Note) : "waiting · " + r.Note);
            UpdateMismatchWarning();
            StepCompanion(nowMs, r.IsMultiplayer);
            return;
        }
        Decision d = r.Decision;
        int episode = _scanner.Episode;
        if (episode != _lastEpisode)
        {
            _lastEpisode = episode;
            ResetRunState();
            _autoPlayWarning = "";
        }
        long t0 = Stopwatch.GetTimestamp();
        int encodedStep = (_skipNextStepIncrement && r.State == ScanState.Ask && !r.IsTeammateView && _step > 0) ? _step : _step + 1;
        Player? soloPlayer = r.IsMultiplayer ? r.TargetPlayer : null;
        byte[] frame = _frames.Encode(d, episode, encodedStep, _autoSteps, soloPlayer);
        _encodeMs = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
        ulong hash = FrameSource.ContentHash(frame);
        ulong targetNetId = r.IsMultiplayer ? (r.TargetPlayer?.NetId ?? 0UL) : 0UL;
        AskDecision = (r.State == ScanState.Ask && !r.IsTeammateView) ? d : null;
        if (r.IsTeammateView && _lastMarked >= 0)
        {
            _marks.Clear();
            _lastMarked = -1;
        }
        bool sameView = hash == _lastHash
            && r.IsTeammateView == _shownIsTeammateView
            && targetNetId == _shownTargetNetId
            && r.CoopVisionLinked == _shownCoopVisionLinked;
        if (sameView)
        {
            ConnectionStatus(null);
            UpdateMismatchWarning();
            if (!_settings.Visible && !r.IsTeammateView && _lastMarked < 0 && ((_shownSerial == _serial && _reply != null) || _shownState == ScanState.Auto))
            {
                Render();
            }
            StepCompanion(nowMs, r.IsMultiplayer);
            return;
        }
        ulong prevLocalHash = _lastLocalHash;
        _lastHash = hash;
        if (!r.IsTeammateView)
        {
            _lastLocalHash = hash;
        }
        _serverError = "";
        bool returnedToSameLocal = !r.IsTeammateView
            && r.State == ScanState.Ask
            && _askedOpen
            && _step > 0
            && hash == prevLocalHash
            && InputLog.Events.Count == 0;
        if (!r.IsTeammateView && !returnedToSameLocal)
        {
            ResolvePrevious(r);
        }
        _shownState = r.State;
        _shownKind = d.Kind;
        _shownIsMultiplayer = r.IsMultiplayer;
        _shownIsTeammateView = r.IsTeammateView;
        _shownPlayerCount = r.PlayerCount;
        _shownTargetName = r.TargetName;
        _shownCoopVisionLinked = r.CoopVisionLinked;
        _shownTargetNetId = targetNetId;
        _shownActions.Clear();
        _shownActions.AddRange(d.Actions);
        _shownAutoIndex = r.AutoIndex;
        _shownSelection = d.Kind == DecisionKind.CardSelect ? r.Selection : null;
        _shownSelKind = d.Context is CardSelectContext scx ? scx.Kind : CardSelectKind.Unknown;
        _shownPicked.Clear();
        if (d.Context is CardSelectContext scx2)
        {
            _shownPicked.AddRange(scx2.Picked);
        }
        _lastMarked = -1;
        _shownLabels.Clear();
        for (int i = 0; i < d.Actions.Count; i++)
        {
            _shownLabels.Add(Labels.Of(d, i));
        }
        _contextLine = ContextLine(d, r);
        _reply = null;
        Request req = new Request { Serial = ++_serial, Frame = frame };
        req.Header["op"] = "infer";
        req.Header["id"] = _serial;
        req.Header["game"] = r.IsMultiplayer && r.TargetPlayer != null
            ? _session + "-" + episode + "-p" + r.TargetPlayer.NetId
            : _session + "-" + episode;
        int loggedPrev = (r.State == ScanState.Ask && !r.IsTeammateView && !returnedToSameLocal) ? _prevAction : -1;
        if (r.IsTeammateView || returnedToSameLocal)
        {
            req.Header["prev_action"] = -1;
            req.Header["peek"] = true;
        }
        else if (r.State == ScanState.Ask)
        {
            if (_skipNextStepIncrement && _step > 0)
            {
                _skipNextStepIncrement = false;
            }
            else
            {
                _step++;
                _skipNextStepIncrement = false;
            }
            req.Header["prev_action"] = _prevAction;
            req.Header["peek"] = false;
            _autoSteps = 0;
            _asked.Clear();
            _asked.AddRange(d.Actions);
            _askedLabels.Clear();
            _askedLabels.AddRange(_shownLabels);
            _askedKind = d.Kind;
            _askedSelection = r.Selection;
            _askedPicked = r.Selection != null ? (int[])r.Selection.Context.OptionPicked.Clone() : Array.Empty<int>();
            _askedOpen = true;
            _askedReply = null;
            _prevAction = -1;
        }
        else
        {
            if (!r.UiOnly)
            {
                _autoSteps++;
            }
            req.Header["prev_action"] = -1;
            req.Header["peek"] = true;
        }
        if (_cfg.DumpFrames)
        {
            string dir = Path.Combine(Log.Dir, "frames", _session + "-" + episode);
            Directory.CreateDirectory(dir);
            File.WriteAllBytes(Path.Combine(dir, $"{_serial:D5}-{d.Kind}{(r.State == ScanState.Auto ? "-auto" : "")}.bin"), frame);
        }
        _client.Post(req);
        Log.Info($"decision #{_serial} {r.State} {d.Kind} actions={d.Actions.Count} prev={loggedPrev} encode={_encodeMs:0.00}ms bytes={frame.Length}");
        ConnectionStatus(null);
        Render();
        StepCompanion(nowMs, r.IsMultiplayer);
    }

    private void StepCompanion(double nowMs, bool isMultiplayer)
    {
        if (!isMultiplayer || _scanner.TargetMode != AdvisorTargetMode.Dual || !_client.Connected)
        {
            if (_compState != ScanState.NoRun || _compTargetNetId != 0)
            {
                ClearCompanionState();
            }
            else
            {
                _hud.SetCompanionVisible(false);
            }
            return;
        }

        ScanResult comp = _scanner.ScanCompanion();
        if (comp.State == ScanState.NoRun || comp.TargetPlayer == null)
        {
            ClearCompanionState();
            return;
        }

        ulong netId = comp.TargetPlayer.NetId;
        bool switchedMate = netId != _compTargetNetId;
        if (switchedMate)
        {
            _compTargetNetId = netId;
            _compLastHash = 0;
            _compReply = null;
            _compPwin = null;
            _compModelChar = "";
            _compContextLine = "";
            _compTotalMs = null;
            _compLastValidMs = 0;
            _compLabels.Clear();
        }
        _compTargetName = comp.TargetName;
        _compTargetChar = Labels.NormalizeCharacterId(comp.TargetPlayer.Character?.Id.Entry);
        _compLinked = comp.CoopVisionLinked;

        if (comp.State == ScanState.Busy)
        {
            bool transientBusy = !switchedMate
                && _compReply != null
                && nowMs - _compLastValidMs < 700.0
                && comp.Note is "busy" or "ExecutorRunning" or "QueueNotEmpty";
            if (transientBusy)
            {
                return;
            }
            bool changed = _compState != ScanState.Busy || _compBusyNote != comp.Note || switchedMate;
            _compState = ScanState.Busy;
            _compBusyNote = comp.Note;
            if (changed)
            {
                _compLastHash = 0;
                RenderCompanion();
            }
            return;
        }

        Decision d = comp.Decision;
        int episode = _scanner.Episode;
        long ct0 = Stopwatch.GetTimestamp();
        byte[] frame = _frames.Encode(d, episode, 0, 0, comp.TargetPlayer);
        double compEncMs = (Stopwatch.GetTimestamp() - ct0) * 1000.0 / Stopwatch.Frequency;
        ulong hash = FrameSource.ContentHash(frame);
        bool sameComp = !switchedMate
            && hash == _compLastHash
            && _compState == comp.State
            && _compKind == d.Kind;
        if (sameComp)
        {
            return;
        }

        _compLastHash = hash;
        _compState = comp.State;
        _compKind = d.Kind;
        _compBusyNote = "";
        _compEncodeMs = compEncMs;
        _compContextLine = CompanionContextLine(d, comp);
        _compReply = null;
        _compLabels.Clear();
        for (int i = 0; i < d.Actions.Count; i++)
        {
            _compLabels.Add(Labels.Of(d, i));
        }

        Request req = new Request { Serial = ++_compSerial, Frame = frame };
        req.Header["op"] = "infer";
        req.Header["id"] = _compSerial;
        req.Header["game"] = _session + "-" + episode + "-p" + netId;
        req.Header["prev_action"] = -1;
        req.Header["peek"] = true;
        _client.PostCompanion(req);
        RenderCompanion();
    }

    private void PollCompanionReply()
    {
        JsonObject? reply = _client.TakeCompanionReply(out long serial);
        if (reply == null || serial != _compSerial)
        {
            return;
        }
        // Strictly isolated from local player's _liveModelCharacter / _topBarWinRate / _marks / mismatch banner.
        _compShownSerial = serial;
        if (reply["ok"]?.GetValue<bool>() != true)
        {
            _compReply = null;
            _compBusyNote = (string?)reply["error"] ?? "error";
            RenderCompanion();
            return;
        }
        _compReply = reply;
        if (reply["model_character"] is JsonValue mcv && mcv.TryGetValue(out string? mcs) && !string.IsNullOrEmpty(mcs))
        {
            _compModelChar = Labels.NormalizeCharacterId(mcs);
        }
        double? pwin = Num(reply["pwin"]);
        if (pwin.HasValue)
        {
            _compPwin = pwin;
        }
        double? inferMs = Num(reply["infer_ms"]);
        _compTotalMs = inferMs.HasValue ? inferMs.Value + _compEncodeMs : null;
        _compLastValidMs = _clock.Elapsed.TotalMilliseconds;
        RenderCompanion();
    }

    private static string CompanionContextLine(Decision d, ScanResult comp)
    {
        bool zh = Labels.Chinese;
        string kind = Labels.Kind(d.Kind);
        if (d.Context is CombatContext cc && cc.State != null)
        {
            Player? p = comp.TargetPlayer;
            var pcs = p?.PlayerCombatState;
            string hp = p?.Creature != null ? $" · HP {p.Creature.CurrentHp}/{p.Creature.MaxHp}" : "";
            string en = pcs != null ? (zh ? $" · 能量 {pcs.Energy}" : $" · E {pcs.Energy}") : "";
            return kind + (zh ? $" · 回合 {cc.State.RoundNumber}" : $" · T{cc.State.RoundNumber}") + en + hp;
        }
        if (d.Context is CardSelectContext sc)
        {
            string sub = sc.Kind == CardSelectKind.DeckUpgrade ? (zh ? " · 升级" : " · Upgrade") : "";
            return kind + sub;
        }
        RunState? run = d.Episode?.Run;
        string floor = run == null ? "" : (zh ? $" · 第{run.CurrentActIndex + 1}幕 {run.TotalFloor}层" : $" · A{run.CurrentActIndex + 1} F{run.TotalFloor}");
        return kind + floor;
    }

    private void RenderCompanion()
    {
        if (_scanner.TargetMode != AdvisorTargetMode.Dual || !IsInMultiplayerRun() || _compTargetNetId == 0)
        {
            _hud.SetCompanionVisible(false);
            return;
        }
        bool zh = Labels.Chinese;
        string name = string.IsNullOrEmpty(_compTargetName) ? (zh ? "队友" : "Ally") : _compTargetName;
        string title = _compLinked ? $"🔗 {name}" : (zh ? $"◆ 队友·{name}" : $"◆ Ally·{name}");

        bool modelMismatch = !string.IsNullOrEmpty(_compTargetChar)
            && !string.IsNullOrEmpty(_compModelChar)
            && !string.Equals(_compTargetChar, _compModelChar, StringComparison.OrdinalIgnoreCase);
        string msStr = _compTotalMs.HasValue ? $" · {_compTotalMs.Value:0}ms" : "";
        string modelBadge = !string.IsNullOrEmpty(_compModelChar)
            ? (modelMismatch
                ? (zh ? $"⚠ {Labels.CharacterName(_compModelChar)}模型" : $"⚠ {Labels.CharacterName(_compModelChar)}")
                : (zh ? $"{Labels.CharacterName(_compModelChar)}模型{msStr}" : $"{Labels.CharacterName(_compModelChar)}{msStr}"))
            : (!string.IsNullOrEmpty(_compTargetChar) ? Labels.CharacterName(_compTargetChar) : "");

        if (_compState == ScanState.Busy)
        {
            string busyMsg = zh ? "等待中 · " + BusyText(_compBusyNote) : "waiting · " + _compBusyNote;
            _hud.SetCompanion(title, modelBadge, modelMismatch, "", _compPwin, busyMsg, null);
            return;
        }

        string ctx = string.IsNullOrEmpty(_compContextLine) ? Labels.Kind(_compKind) : _compContextLine;
        JsonObject? reply = _compShownSerial == _compSerial ? _compReply : null;
        if (reply == null)
        {
            List<HudRow> pending = new List<HudRow>();
            for (int i = 0; i < Math.Min(_compLabels.Count, 5); i++)
            {
                pending.Add(new HudRow { Text = _compLabels[i], Prob = 0, DeltaLogit = 0, Pending = true });
            }
            string waitStatus = string.IsNullOrEmpty(_compBusyNote)
                ? (zh ? "推理中…" : "thinking…")
                : _compBusyNote;
            _hud.SetCompanion(title, modelBadge, modelMismatch, ctx, _compPwin, waitStatus, pending);
            return;
        }

        JsonArray acts = (JsonArray)reply["actions"]!;
        List<(HudRow row, int count, int firstOrder)> merged = new List<(HudRow, int, int)>();
        for (int i = 0; i < acts.Count; i++)
        {
            JsonObject a = (JsonObject)acts[i]!;
            int row = (int)a["row"]!;
            string text = row < _compLabels.Count ? _compLabels[row] : "#" + row;
            double prob = (double)a["prob"]!, delta = (double)a["delta_logit"]!;
            bool banned = a["banned"]?.GetValue<bool>() == true;
            int k = merged.FindIndex(m => m.row.Text == text && m.row.Banned == banned && Math.Abs(m.row.DeltaLogit - delta) < 1e-5);
            if (k >= 0)
            {
                HudRow r0 = merged[k].row;
                r0.Prob += prob;
                merged[k] = (r0, merged[k].count + 1, merged[k].firstOrder);
                continue;
            }
            merged.Add((new HudRow { Text = text, Prob = prob, DeltaLogit = delta, Banned = banned }, 1, i));
        }
        merged.Sort((x, y) =>
            x.row.Banned != y.row.Banned ? x.row.Banned.CompareTo(y.row.Banned) :
            x.firstOrder.CompareTo(y.firstOrder));
        List<HudRow> rows = new List<HudRow>(5);
        for (int i = 0; i < merged.Count && rows.Count < 5; i++)
        {
            HudRow h = merged[i].row;
            if (merged[i].count > 1)
            {
                h.Text += zh ? $"（同牌{merged[i].count}张）" : $" ({merged[i].count} copies)";
            }
            h.Best = i == 0 && _compState == ScanState.Ask;
            rows.Add(h);
        }
        string? autoStatus = _compState == ScanState.Auto
            ? (zh ? "自动推进" : "auto-advance")
            : null;
        _hud.SetCompanion(title, modelBadge, modelMismatch, ctx, _compPwin, autoStatus, rows);
    }

    private void ResolvePrevious(ScanResult now)
    {
        if (!_askedOpen)
        {
            InputLog.Events.Clear();
            return;
        }
        _askedOpen = false;
        int action = _askedKind == DecisionKind.CardSelect && _askedSelection != null
            ? SelectionStep(now)
            : InputLog.Match(_asked, InputLog.Events);
        InputLog.Events.Clear();
        _prevAction = action;
        if (_cfg.LogDecisions)
        {
            DecisionLog(action);
        }
    }

    private int SelectionStep(ScanResult now)
    {
        CardSelectBuilder sel = _askedSelection!;
        if (now.Selection != null && ReferenceEquals(now.Selection.Prompt, sel.Prompt))
        {
            int[] picked = now.Selection.Context.OptionPicked;
            int changed = -1;
            for (int i = 0; i < picked.Length; i++)
            {
                int diff = picked[i] - _askedPicked[i];
                if (diff == 0)
                {
                    continue;
                }
                if (diff != 1 || changed >= 0)
                {
                    return -1;
                }
                changed = i;
            }
            return changed < 0 ? -1 : FindAsked(Verb.SelectCard, changed);
        }
        if (sel.Prompt.Task == null || !sel.Prompt.Task.IsCompletedSuccessfully)
        {
            return -1;
        }
        int before = 0;
        foreach (int c in _askedPicked)
        {
            before += c;
        }
        object? result = sel.Prompt.Task.GetType().GetProperty("Result")!.GetValue(sel.Prompt.Task);
        List<CardModel> final = result switch
        {
            CardModel one => new List<CardModel> { one },
            IEnumerable<CardModel> many => new List<CardModel>(many),
            _ => new List<CardModel>(),
        };
        if (final.Count == 0)
        {
            int skip = FindAsked(Verb.Skip, -1);
            return skip >= 0 ? skip : FindAsked(Verb.Cancel, -1);
        }
        if (final.Count == before)
        {
            return FindAsked(Verb.ConfirmSelection, -1);
        }
        if (final.Count == before + 1)
        {
            foreach (CardModel c in final)
            {
                int o = sel.OrdinalOf(c);
                if (o >= 0 && _askedPicked[o] < CountIn(final, sel, o))
                {
                    return FindAsked(Verb.SelectCard, o);
                }
            }
        }
        return -1;
    }

    private static int CountIn(List<CardModel> cards, CardSelectBuilder sel, int ordinal)
    {
        int n = 0;
        foreach (CardModel c in cards)
        {
            if (sel.OrdinalOf(c) == ordinal)
            {
                n++;
            }
        }
        return n;
    }

    private int FindAsked(Verb verb, int sourceIndex)
    {
        for (int i = 0; i < _asked.Count; i++)
        {
            if (_asked[i].Verb == verb && (sourceIndex < 0 || _asked[i].Source.Index == sourceIndex))
            {
                return i;
            }
        }
        return -1;
    }

    private void DecisionLog(int action)
    {
        JsonObject? reply = _askedReply;
        JsonArray top = new JsonArray();
        if (reply?["actions"] is JsonArray acts)
        {
            for (int i = 0; i < Math.Min(3, acts.Count); i++)
            {
                int row = (int)acts[i]!["row"]!;
                top.Add(new JsonObject { ["row"] = row, ["label"] = row < _askedLabels.Count ? _askedLabels[row] : "?", ["prob"] = (double)acts[i]!["prob"]! });
            }
        }
        JsonObject line = new JsonObject
        {
            ["t"] = DateTime.Now.ToString("o"),
            ["game"] = _session + "-" + _lastEpisode,
            ["step"] = _step,
            ["kind"] = _askedKind.ToString(),
            ["pwin"] = reply?["pwin"]?.DeepClone(),
            ["ux_guard_event"] = reply?["ux_guard_event"]?.DeepClone(),
            ["top3"] = top,
            ["chosen"] = action,
            ["chosen_label"] = action >= 0 && action < _askedLabels.Count ? _askedLabels[action] : null,
            ["agrees"] = top.Count > 0 && action >= 0 && (int)top[0]!["row"]! == action,
        };
        File.AppendAllText(Path.Combine(Log.Dir, "decisions-" + DateTime.Now.ToString("yyyyMMdd") + ".jsonl"), line.ToJsonString() + "\n");
    }

    private void PollReply()
    {
        JsonObject? reply = _client.TakeReply(out long serial);
        if (reply == null)
        {
            return;
        }
        // Always sync model metadata and reset_flags even if a newer scan superseded this serial,
        // so a slow auto-switch / reset_flags_mismatch negotiation is never dropped.
        ApplyModelMetaFromReply(reply, isFullHello: false);
        if (reply["reset_flags"] is JsonValue rfv && rfv.TryGetValue(out int rf))
        {
            bool changed = ApplyResetFlags(rf);
            if (reply["ok"]?.GetValue<bool>() != true && string.Equals((string?)reply["error"], "reset_flags_mismatch", StringComparison.Ordinal))
            {
                if (changed)
                {
                    _rfMismatchStreak = 0;
                    _lastMismatchRf = rf;
                }
                else
                {
                    if (_lastMismatchRf == rf)
                    {
                        _rfMismatchStreak++;
                    }
                    else
                    {
                        _lastMismatchRf = rf;
                        _rfMismatchStreak = 1;
                    }
                    if (_rfMismatchStreak >= 2)
                    {
                        _shownSerial = serial;
                        _reply = null;
                        _serverError = Labels.Chinese
                            ? $"观测协议不匹配 (reset_flags={rf})：请确认 SpireAdvisor Mod 与本地推理服务已同步更新到同一版本"
                            : $"Frame schema mismatch (reset_flags={rf}): ensure SpireAdvisor mod and inference server are updated to the same version";
                        UpdateHeaderModel();
                        UpdateMismatchWarning();
                        ConnectionStatus(null);
                        Render();
                        return;
                    }
                    _lastHash = 0;
                    _reply = null;
                    _askedOpen = false;
                    _prevAction = -1;
                }
                _serverError = "";
                if (_shownState == ScanState.Ask && _step > 0)
                {
                    _skipNextStepIncrement = true;
                }
                _nextScan = 0;
                UpdateHeaderModel();
                UpdateMismatchWarning();
                return;
            }
        }
        if (serial != _serial)
        {
            return;
        }
        if (reply["ok"]?.GetValue<bool>() != true)
        {
            _shownSerial = serial;
            _reply = null;
            _serverError = (Labels.Chinese ? "推理服务报错: " : "server error: ") + (string?)reply["error"];
            UpdateHeaderModel();
            UpdateMismatchWarning();
            ConnectionStatus(null);
            Render();
            return;
        }
        _rfMismatchStreak = 0;
        _lastMismatchRf = 0;
        _serverError = "";
        _shownSerial = serial;
        _reply = reply;
        if (_shownState == ScanState.Ask && !_shownIsTeammateView)
        {
            _askedReply = reply;
        }
        ConnectionStatus(null);
        Render();
    }

    private void RefreshMultiplayerQuickActions()
    {
        if (!_client.Connected || !IsInMultiplayerRun())
        {
            _hud.SetQuickActions(null);
            return;
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || run.Players.Count <= 1)
        {
            _hud.SetQuickActions(null);
            return;
        }
        Player me = LocalContext.GetMe(run) ?? run.Players[0];
        List<Player> mates = new List<Player>(run.Players.Count - 1);
        for (int i = 0; i < run.Players.Count; i++)
        {
            Player p = run.Players[i];
            if (!ReferenceEquals(p, me) && p.NetId != me.NetId)
            {
                mates.Add(p);
            }
        }
        if (mates.Count == 0)
        {
            _hud.SetQuickActions(null);
            return;
        }

        bool zh = Labels.Chinese;
        AdvisorTargetMode mode = _scanner.TargetMode;
        List<(string Label, Action OnClick)> actions = new List<(string, Action)>(3);

        string dualLabel = mode == AdvisorTargetMode.Dual
            ? (zh ? "✓ 双人同屏" : "✓ Dual")
            : (zh ? "双人同屏" : "Dual");
        actions.Add((dualLabel, () =>
        {
            _scanner.TargetMode = AdvisorTargetMode.Dual;
            _lastHash = 0;
            _compLastHash = 0;
            RequestImmediateScan();
            RefreshMultiplayerQuickActions();
        }));

        string selfLabel = mode == AdvisorTargetMode.SelfOnly
            ? (zh ? "✓ 仅自己" : "✓ Self")
            : (zh ? "仅自己" : "Self Only");
        actions.Add((selfLabel, () =>
        {
            _scanner.TargetMode = AdvisorTargetMode.SelfOnly;
            ClearCompanionState();
            _lastHash = 0;
            RequestImmediateScan();
            RefreshMultiplayerQuickActions();
        }));

        int curIdx = mates.FindIndex(p => p.NetId == _scanner.PinnedTeammateNetId);
        Player shownMate = curIdx >= 0 ? mates[curIdx] : mates[0];
        string mateName = ShortName(CoopVisionBridge.GetPlayerDisplayName(run, shownMate));
        if (mates.Count == 1)
        {
            string mateLabel = mode == AdvisorTargetMode.Teammate
                ? (zh ? $"✓ 单看: {mateName}" : $"✓ Ally: {mateName}")
                : (zh ? $"👁 单看: {mateName}" : $"👁 Ally: {mateName}");
            actions.Add((mateLabel, () =>
            {
                _scanner.PinnedTeammateNetId = shownMate.NetId;
                _scanner.TargetMode = _scanner.TargetMode == AdvisorTargetMode.Teammate
                    ? AdvisorTargetMode.Dual
                    : AdvisorTargetMode.Teammate;
                if (_scanner.TargetMode == AdvisorTargetMode.Teammate)
                {
                    ClearCompanionState();
                }
                _lastHash = 0;
                _compLastHash = 0;
                RequestImmediateScan();
                RefreshMultiplayerQuickActions();
            }));
        }
        else
        {
            string cycleLabel = mode == AdvisorTargetMode.Teammate
                ? (zh ? $"✓ 队友: {mateName}" : $"✓ Ally: {mateName}")
                : (zh ? $"换队友: {mateName}" : $"Next: {mateName}");
            actions.Add((cycleLabel, () =>
            {
                int idx = mates.FindIndex(p => p.NetId == _scanner.PinnedTeammateNetId);
                Player next = idx >= 0 ? mates[(idx + 1) % mates.Count] : mates[0];
                _scanner.PinnedTeammateNetId = next.NetId;
                if (_scanner.TargetMode == AdvisorTargetMode.SelfOnly)
                {
                    _scanner.TargetMode = AdvisorTargetMode.Dual;
                }
                _lastHash = 0;
                _compLastHash = 0;
                RequestImmediateScan();
                RefreshMultiplayerQuickActions();
            }));
        }

        _hud.SetQuickActions(actions);
    }

    private static string ShortName(string name)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            return "?";
        }
        string trimmed = name.Trim();
        return trimmed.Length <= 8 ? trimmed : trimmed.Substring(0, 7) + "…";
    }

    private void ConnectionStatus(string? busy)
    {
        if (_client.Connected)
        {
            RefreshMultiplayerQuickActions();
            string? status = busy;
            if (string.IsNullOrEmpty(status))
            {
                bool waitingInfer = _shownState is ScanState.Ask or ScanState.Auto && (_shownSerial != _serial || _reply == null);
                status = !string.IsNullOrEmpty(_serverError) ? _serverError
                    : _modelSwitching ? (Labels.Chinese ? "⏳ 正在切换并加载模型…" : "⏳ Switching & loading model…")
                    : waitingInfer ? (Labels.Chinese ? "⏳ 正在推理 / 切换模型…" : "⏳ Thinking / switching model…")
                    : _autoPlayMismatchPaused ? (Labels.Chinese ? "⏸ 自动爬塔已暂停：角色与模型不匹配（切换匹配模型后自动恢复）" : "⏸ Auto-Play paused: character/model mismatch (resumes once matched)")
                    : !string.IsNullOrEmpty(_autoPlayWarning) ? _autoPlayWarning
                    : null;
            }
            _hud.SetStatus(status);
            return;
        }

        bool zh = Labels.Chinese;
        ManagedServer? srv = _server;
        if (srv == null)
        {
            _hud.SetQuickActions(null);
            _hud.SetStatus((zh ? "未连接推理服务（自动重连中）" : "inference server not connected (retrying) ") + _cfg.ServerHost + ":" + _cfg.ServerPort);
            return;
        }

        switch (srv.State)
        {
            case ManagedServerState.WaitingForModels:
                _hud.SetStatus(zh
                    ? "未找到模型权重 (.pt)：请从 GitHub 下载角色权重放入 models 目录（放好后几秒内自动启动，无需重启游戏）"
                    : "No .pt model weights found: download weights from GitHub into the models folder (auto-starts in seconds, no restart needed)");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "📂 打开模型目录" : "📂 Open Models Folder", srv.OpenModelsFolder),
                    (zh ? "🌐 下载模型" : "🌐 Download Models", srv.OpenDownloadPage),
                });
                break;

            case ManagedServerState.InstallingPython:
                _hud.SetStatus(zh
                    ? "首次启动：未检测到本机 Python，正在自动下载绿色便携版 Python 3.11（仅约 11 MB，免安装不改系统）…"
                    : "First-time setup: downloading portable Python 3.11 (~11 MB, isolated, no system install)…");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "📄 查看进度日志" : "📄 View Setup Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.CreatingVenv:
                _hud.SetStatus(zh
                    ? "首次启动：正在自动创建独立 Python 虚拟环境，请稍候…"
                    : "First-time setup: creating isolated Python environment…");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "📄 查看进度日志" : "📄 View Setup Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.InstallingDeps:
                {
                    string prog = srv.Detail;
                    _hud.SetStatus(string.IsNullOrEmpty(prog)
                        ? (zh
                            ? "首次启动：正在安装 PyTorch / NumPy（自动测速选源，仅首次需 1~3 分钟）…"
                            : "First-time setup: installing PyTorch / NumPy (auto-selecting fastest mirror)…")
                        : (zh
                            ? $"首次启动：{prog}"
                            : $"First-time setup: {prog}"));
                    _hud.SetQuickActions(new (string, Action)[]
                    {
                        (zh ? "📄 查看进度日志" : "📄 View Setup Log", srv.OpenLogFile),
                    });
                    break;
                }

            case ManagedServerState.Starting:
            case ManagedServerState.Idle:
                _hud.SetStatus(zh
                    ? "正在自动启动本地 AI 推理服务并加载模型…"
                    : "Starting local AI inference server & loading model…");
                _hud.SetQuickActions(null);
                break;

            case ManagedServerState.Running:
                _client.WakeReconnect();
                _hud.SetStatus(zh
                    ? "本地 AI 推理服务已就绪，正在连接…"
                    : "Local AI inference server ready, connecting…");
                _hud.SetQuickActions(null);
                break;

            case ManagedServerState.NoPython:
                _hud.SetStatus(zh
                    ? "未检测到 Python 3.10+：请安装 Python 3.11/3.12（务必勾选 Add python.exe to PATH）后点击重试"
                    : "Python 3.10+ not found: install Python 3.11/3.12 (check 'Add to PATH') then click Retry");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "🌐 下载 Python" : "🌐 Get Python", srv.OpenPythonDownloadPage),
                    (zh ? "🔄 重试" : "🔄 Retry", srv.RequestRestart),
                    (zh ? "📄 日志" : "📄 Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.InstallFailed:
            case ManagedServerState.Failed:
                string err = string.IsNullOrEmpty(srv.Detail) ? "" : $" ({srv.Detail})";
                _hud.SetStatus((zh ? "本地推理服务启动失败" : "Local inference server failed") + err);
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "🔄 重试" : "🔄 Retry", srv.RequestRestart),
                    (zh ? "📂 模型目录" : "📂 Models", srv.OpenModelsFolder),
                    (zh ? "📄 查看日志" : "📄 View Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.NoServerFiles:
                _hud.SetStatus(zh
                    ? "未找到内置推理服务文件 (server/)，请手动启动推理服务或重新订阅最新工坊版本"
                    : "Bundled server/ files not found; start inference server manually or re-subscribe Workshop");
                _hud.SetQuickActions(null);
                break;

            default:
                _hud.SetQuickActions(null);
                _hud.SetStatus((zh ? "未连接推理服务（自动重连中）" : "inference server not connected (retrying) ") + _cfg.ServerHost + ":" + _cfg.ServerPort);
                break;
        }
    }

    private void UpdateHeaderModel()
    {
        JsonObject? hello = _client.Hello;
        string modelLabel = _liveModelName;
        int modelVer = _liveModelVersion;
        if (string.IsNullOrEmpty(modelLabel) && hello?["model"] is JsonObject m)
        {
            modelLabel = (string?)m["name"] ?? "";
            if (m["version"] is JsonValue hv && hv.TryGetValue(out int hvi))
            {
                modelVer = hvi;
            }
        }
        string modePrefix = string.Equals(_liveSelectionMode, "manual", StringComparison.OrdinalIgnoreCase)
            ? (Labels.Chinese ? "[手动] " : "[Pin] ")
            : "";
        string autoBadge = !_autoPlay.Enabled
            ? ""
            : _autoPlayMismatchPaused
                ? (Labels.Chinese ? " · 自动暂停(不匹配)" : " · AUTO PAUSED")
                : (Labels.Chinese ? " · 自动运行" : " · AUTO");
        if (!string.IsNullOrEmpty(modelLabel))
        {
            _hud.SetModel(modePrefix + modelLabel + (modelVer > 0 ? " · v" + modelVer : "") + autoBadge);
        }
        else if (_autoPlay.Enabled)
        {
            _hud.SetModel(_autoPlayMismatchPaused
                ? (Labels.Chinese ? "自动暂停(不匹配)" : "AUTO PAUSED")
                : (Labels.Chinese ? "自动运行" : "AUTO"));
        }
        else
        {
            _hud.SetModel("");
        }
    }

    private void Render()
    {
        UpdateHeaderModel();
        UpdateMismatchWarning();
        if (_shownState is ScanState.NoRun or ScanState.Multiplayer)
        {
            return;
        }
        string kind = Labels.Kind(_shownKind);
        JsonObject? reply = _shownSerial == _serial ? _reply : null;
        string? uxEv = reply?["ux_guard_event"]?.GetValue<string>();
        string uxNote = uxEv switch
        {
            "poison_lethal" => Labels.Chinese ? " · [UXGuard 毒杀收尾]" : " · [UXGuard poison lethal]",
            "reward_reopen" => Labels.Chinese ? " · [UXGuard 防重开]" : " · [UXGuard no-reopen]",
            "pointless_potion_discard" => Labels.Chinese ? " · [UXGuard 防弃药]" : " · [UXGuard keep potion]",
            "trial_double_down" => Labels.Chinese ? " · [UXGuard 拦截审判弃局]" : " · [UXGuard blocked Trial abandon]",
            "reward_relic_order" or "relic_before_card" => Labels.Chinese ? " · [UXGuard 先领遗物再选牌]" : " · [UXGuard claim relic first]",
            _ => "",
        };
        _hud.SetContext(TargetPrefix() + (_shownState == ScanState.Auto
            ? kind + (Labels.Chinese ? " · 自动推进（训练时不询问模型）" : " · auto-advanced (not asked in training)")
            : kind + _contextLine) + uxNote);
        bool compactDual = _shownIsMultiplayer && !_shownIsTeammateView && _scanner.TargetMode == AdvisorTargetMode.Dual && _hud.DualHorizontal && !_hud.Detailed;
        int rowLimit = compactDual ? Math.Min(_cfg.TopN, 5) : _cfg.TopN;
        if (reply == null)
        {
            List<HudRow> pending = new List<HudRow>();
            for (int i = 0; i < Math.Min(_shownLabels.Count, rowLimit); i++)
            {
                pending.Add(new HudRow { Text = _shownLabels[i], Prob = 0, DeltaLogit = 0, Pending = true });
            }
            string waitFooter = _modelSwitching
                ? (Labels.Chinese ? "切换模型中…" : "switching model…")
                : (Labels.Chinese ? "推理中…" : "thinking…");
            _hud.SetRows(pending, Array.Empty<HudRow>(), "", waitFooter);
            if (_shownState == ScanState.Auto && !_shownIsTeammateView && !_settings.Visible && _shownAutoIndex >= 0 && _shownAutoIndex < _shownActions.Count)
            {
                MarkOnGameUi(Array.Empty<(HudRow, int, int, int)>());
            }
            return;
        }
        bool inCombat = reply["hp_pred"] != null && reply["hp_pred"]!.GetValueKind() != System.Text.Json.JsonValueKind.Null;
        double? pwin = Num(reply["pwin"]);
        if (pwin.HasValue && !_shownIsTeammateView)
        {
            _runPwin = pwin;
            _topBarWinRate.SetWinRate(_runPwin);
        }
        _hud.SetMetrics(pwin, Num(reply["value"]), inCombat ? Num(reply["hp_pred"]) : null, Num(reply["floors_pred"]),
            Num(reply["infer_ms"]) + _encodeMs);
        JsonArray acts = (JsonArray)reply["actions"]!;
        // Collapse identical actions (e.g. duplicate cards in hand) while STRICTLY preserving the server's
        // single-action policy order (firstOrder) so HUD Top-1, gold highlight, F9 AssistTop, and F10 AutoPlay
        // ALWAYS agree on the exact same action.
        List<(HudRow row, int count, int first, int firstOrder)> merged = new List<(HudRow, int, int, int)>();
        for (int i = 0; i < acts.Count; i++)
        {
            JsonObject a = (JsonObject)acts[i]!;
            int row = (int)a["row"]!;
            string text = row < _shownLabels.Count ? _shownLabels[row] : "#" + row;
            double prob = (double)a["prob"]!, delta = (double)a["delta_logit"]!;
            bool banned = a["banned"]?.GetValue<bool>() == true;
            int k = merged.FindIndex(m => m.row.Text == text && m.row.Banned == banned && Math.Abs(m.row.DeltaLogit - delta) < 1e-5);
            if (k >= 0)
            {
                HudRow r0 = merged[k].row;
                r0.Prob += prob;
                merged[k] = (r0, merged[k].count + 1, merged[k].first, merged[k].firstOrder);
                continue;
            }
            merged.Add((new HudRow { Text = text, Prob = prob, DeltaLogit = delta, Banned = banned }, 1, row, i));
        }
        merged.Sort((x, y) =>
            x.row.Banned != y.row.Banned ? x.row.Banned.CompareTo(y.row.Banned) :
            x.firstOrder.CompareTo(y.firstOrder));
        List<HudRow> rows = new List<HudRow>();
        List<HudRow> extra = new List<HudRow>();
        for (int i = 0; i < merged.Count; i++)
        {
            HudRow h = merged[i].row;
            if (merged[i].count > 1)
            {
                h.Text += Labels.Chinese ? $"（同牌{merged[i].count}张）" : $" ({merged[i].count} copies)";
            }
            h.Best = i == 0 && _shownState == ScanState.Ask;
            int first = merged[i].first;
            if (rows.Count < rowLimit)
            {
                rows.Add(h);
            }
            else if (_shownKind == DecisionKind.Combat && first < _shownActions.Count
                     && _shownActions[first].Verb is Verb.EndTurn or Verb.UsePotion)
            {
                extra.Add(h);
            }
        }
        string footer = Labels.Chinese
            ? $"熵 {Num(reply["entropy"]):0.00} (归一 {Num(reply["entropy_norm"]):0.00}) · 合法动作 {acts.Count} · 步 {_step} · 编码 {_encodeMs:0.0} ms"
            : $"entropy {Num(reply["entropy"]):0.00} (norm {Num(reply["entropy_norm"]):0.00}) · {acts.Count} legal · step {_step} · encode {_encodeMs:0.0} ms";
        _hud.SetRows(rows, extra, "", footer);
        MarkOnGameUi(merged);
    }

    private long _lastMarked = -1;
    private readonly List<(int row, double prob)> _ranked = new List<(int, double)>();
    private double _nextResolve;

    private void RefreshMarks(double now)
    {
        if (_shownIsTeammateView)
        {
            if (_lastMarked >= 0)
            {
                _marks.Clear();
                _lastMarked = -1;
            }
            return;
        }
        if (now < _nextResolve || _lastMarked < 0 || _lastMarked != _serial || _ranked.Count == 0)
        {
            return;
        }
        _nextResolve = now + 400;
        _marks.Set(_shownKind, _shownActions, _shownSelKind, _shownPicked, _shownSelection, _ranked, _shownState == ScanState.Auto);
    }

    private void MarkOnGameUi(IReadOnlyList<(HudRow row, int count, int first, int firstOrder)> merged)
    {
        if (_shownIsTeammateView)
        {
            if (_lastMarked >= 0)
            {
                _marks.Clear();
                _lastMarked = -1;
            }
            return;
        }
        if (_settings.Visible || _lastMarked == _serial)
        {
            return;
        }
        _lastMarked = _serial;
        List<(int row, double prob)> ranked = _ranked;
        ranked.Clear();
        if (_shownState == ScanState.Auto)
        {
            if (_shownAutoIndex >= 0 && _shownAutoIndex < _shownActions.Count)
            {
                ranked.Add((_shownAutoIndex, 1.0));
            }
        }
        else
        {
            int maxMarks = _cfg.HighlightTopK;
            for (int i = 0; i < merged.Count && ranked.Count < maxMarks; i++)
            {
                if (!merged[i].row.Banned)
                {
                    ranked.Add((merged[i].first, merged[i].row.Prob));
                }
            }
        }
        _marks.Set(_shownKind, _shownActions, _shownSelKind, _shownPicked, _shownSelection, ranked, _shownState == ScanState.Auto);
    }

    private static double? Num(JsonNode? n) => n == null || n.GetValueKind() == System.Text.Json.JsonValueKind.Null ? null : (double)n;

    private string TargetPrefix()
    {
        if (!_shownIsMultiplayer)
        {
            return "";
        }
        bool zh = Labels.Chinese;
        if (_shownIsTeammateView)
        {
            string name = string.IsNullOrEmpty(_shownTargetName) ? (zh ? "队友" : "Ally") : _shownTargetName;
            if (_shownCoopVisionLinked)
            {
                return zh ? $"[CoopVision·{name}] " : $"[CoopVision·{name}] ";
            }
            return zh ? $"[队友·{name}] " : $"[Ally·{name}] ";
        }
        return zh ? $"[联机{_shownPlayerCount}P] " : $"[Co-op {_shownPlayerCount}P] ";
    }

    private static string ContextLine(Decision d, ScanResult r)
    {
        bool zh = Labels.Chinese;
        RunState? run = d.Episode?.Run;
        string floor = run == null ? "" : (zh ? $" · 第{run.CurrentActIndex + 1}幕 {run.TotalFloor}层" : $" · act {run.CurrentActIndex + 1} floor {run.TotalFloor}");
        if (d.Context is CombatContext cc && cc.State != null)
        {
            Player? target = r.TargetPlayer ?? (run != null && run.Players.Count > 0 ? (LocalContext.GetMe(run) ?? run.Players[0]) : null);
            var pcs = target?.PlayerCombatState;
            return floor + (zh ? $" · 回合 {cc.State.RoundNumber}" : $" · turn {cc.State.RoundNumber}") + (pcs != null ? (zh ? $" · 能量 {pcs.Energy}" : $" · energy {pcs.Energy}") : "");
        }
        if (d.Context is CardSelectContext sc)
        {
            return floor + (zh ? $" · 已选 {sc.Picked.Count}/{sc.MaxSelect}" : $" · picked {sc.Picked.Count}/{sc.MaxSelect}");
        }
        return floor;
    }

    private static string BusyText(string note) => note switch
    {
        "EnemySide" => "敌方回合",
        "ExecutorRunning" or "QueueNotEmpty" or "busy" => "动作执行中",
        "EndingPlayerTurn" => "回合结束中",
        "ReadyToEndTurn" => "回合已结束，等待队友",
        "Dead" => "当前阵亡，等待队友",
        "map voted" => "已投地图路线，等待队友",
        "treasure voted" => "已选宝箱遗物，等待队友",
        "event voted" => "已投事件选项，等待队友",
        "rest done" => "火堆已操作，等待队友",
        "teammate card select" => "队友选牌/升级中（候选未同步）",
        "teammate rewards" => "队友查看奖励中",
        "teammate idle" => "队友暂无待决策",
        "room change" => "切换房间",
        "popup" => "弹窗",
        "paused" => "已暂停",
        "overlay" => "界面打开中",
        "event loading" => "事件加载中",
        "rest" => "火堆动画中",
        "card select" => "选牌准备中",
        "card reward" => "卡牌奖励准备中",
        "crystal sphere" => "水晶球动画中",
        "selection screen opening" => "选择界面打开中",
        "reviving" => "复活中",
        "game over" => "对局结束",
        _ => note,
    };
}
