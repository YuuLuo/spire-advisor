using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace SpireAdvisor.Net;

/// <summary>
/// Windows process launcher using <c>CreateProcessW</c> with <c>EXTENDED_STARTUPINFO_PRESENT</c> and
/// <c>PROC_THREAD_ATTRIBUTE_HANDLE_LIST</c> so the child process inherits ONLY the explicit stdin/stdout/stderr
/// handles and NEVER inherits Godot's open save-file handles (<c>progress.save</c> / <c>current_run.save</c>).
/// Also strips <c>SENTRY_GODOT_LIB_PATH</c> from the child environment.
/// </summary>
internal static class Win32ProcessLauncher
{
    private const uint HANDLE_FLAG_INHERIT = 0x00000001;
    private const int STARTF_USESTDHANDLES = 0x00000100;
    private const uint CREATE_NO_WINDOW = 0x08000000;
    private const uint CREATE_UNICODE_ENVIRONMENT = 0x00000400;
    private const uint EXTENDED_STARTUPINFO_PRESENT = 0x00080000;
    private static readonly IntPtr PROC_THREAD_ATTRIBUTE_HANDLE_LIST = (IntPtr)0x00020002;
    private const uint GENERIC_READ = 0x80000000;
    private const uint FILE_SHARE_READ = 0x00000001;
    private const uint FILE_SHARE_WRITE = 0x00000002;
    private const uint OPEN_EXISTING = 3;
    private const uint WAIT_OBJECT_0 = 0x00000000;
    private const uint STILL_ACTIVE = 259;

    [StructLayout(LayoutKind.Sequential)]
    private struct SECURITY_ATTRIBUTES
    {
        public int nLength;
        public IntPtr lpSecurityDescriptor;
        [MarshalAs(UnmanagedType.Bool)]
        public bool bInheritHandle;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFOW
    {
        public int cb;
        public string? lpReserved;
        public string? lpDesktop;
        public string? lpTitle;
        public int dwX;
        public int dwY;
        public int dwXSize;
        public int dwYSize;
        public int dwXCountChars;
        public int dwYCountChars;
        public int dwFillAttribute;
        public int dwFlags;
        public short wShowWindow;
        public short cbReserved2;
        public IntPtr lpReserved2;
        public IntPtr hStdInput;
        public IntPtr hStdOutput;
        public IntPtr hStdError;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFOEXW
    {
        public STARTUPINFOW StartupInfo;
        public IntPtr lpAttributeList;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_INFORMATION
    {
        public IntPtr hProcess;
        public IntPtr hThread;
        public int dwProcessId;
        public int dwThreadId;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CreatePipe(
        out SafeFileHandle hReadPipe,
        out SafeFileHandle hWritePipe,
        ref SECURITY_ATTRIBUTES lpPipeAttributes,
        int nSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetHandleInformation(
        SafeFileHandle hObject,
        uint dwMask,
        uint dwFlags);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern SafeFileHandle CreateFileW(
        string lpFileName,
        uint dwDesiredAccess,
        uint dwShareMode,
        ref SECURITY_ATTRIBUTES lpSecurityAttributes,
        uint dwCreationDisposition,
        uint dwFlagsAndAttributes,
        IntPtr hTemplateFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool InitializeProcThreadAttributeList(
        IntPtr lpAttributeList,
        int dwAttributeCount,
        int dwFlags,
        ref IntPtr lpSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool UpdateProcThreadAttribute(
        IntPtr lpAttributeList,
        uint dwFlags,
        IntPtr Attribute,
        IntPtr lpValue,
        IntPtr cbSize,
        IntPtr lpPreviousValue,
        IntPtr lpReturnSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern void DeleteProcThreadAttributeList(IntPtr lpAttributeList);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CreateProcessW(
        string? lpApplicationName,
        StringBuilder lpCommandLine,
        IntPtr lpProcessAttributes,
        IntPtr lpThreadAttributes,
        [MarshalAs(UnmanagedType.Bool)] bool bInheritHandles,
        uint dwCreationFlags,
        IntPtr lpEnvironment,
        string? lpCurrentDirectory,
        ref STARTUPINFOEXW lpStartupInfo,
        out PROCESS_INFORMATION lpProcessInformation);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetExitCodeProcess(IntPtr hProcess, out uint lpExitCode);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool TerminateProcess(IntPtr hProcess, uint uExitCode);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CloseHandle(IntPtr hObject);

    internal sealed class SpawnedProcess : IDisposable
    {
        private IntPtr _hProcess;
        private int _exitCode = -1;
        private bool _exited;
        private bool _disposed;

        public int Id { get; }
        public IntPtr NativeHandle => _hProcess;
        public StreamReader StdOut { get; }
        public StreamReader StdErr { get; }

        public SpawnedProcess(int pid, IntPtr hProcess, SafeFileHandle stdOutRead, SafeFileHandle stdErrRead)
        {
            Id = pid;
            _hProcess = hProcess;
            StdOut = new StreamReader(new FileStream(stdOutRead, System.IO.FileAccess.Read, 4096, isAsync: false), Encoding.UTF8, detectEncodingFromByteOrderMarks: false);
            StdErr = new StreamReader(new FileStream(stdErrRead, System.IO.FileAccess.Read, 4096, isAsync: false), Encoding.UTF8, detectEncodingFromByteOrderMarks: false);
        }

        public bool HasExited
        {
            get
            {
                if (_exited) return true;
                if (_hProcess == IntPtr.Zero) return true;
                if (WaitForSingleObject(_hProcess, 0) == WAIT_OBJECT_0)
                {
                    CaptureExitCode();
                    return true;
                }
                return false;
            }
        }

        public int ExitCode
        {
            get
            {
                if (!_exited) CaptureExitCode();
                return _exitCode;
            }
        }

        private void CaptureExitCode()
        {
            if (_hProcess != IntPtr.Zero && GetExitCodeProcess(_hProcess, out uint code) && code != STILL_ACTIVE)
            {
                _exitCode = unchecked((int)code);
                _exited = true;
            }
        }

        public bool WaitForExit(int timeoutMs)
        {
            if (_exited) return true;
            if (_hProcess == IntPtr.Zero) return true;
            uint w = WaitForSingleObject(_hProcess, timeoutMs < 0 ? 0xFFFFFFFFu : (uint)timeoutMs);
            if (w == WAIT_OBJECT_0)
            {
                CaptureExitCode();
                return true;
            }
            return false;
        }

        public void KillTree()
        {
            if (HasExited) return;
            try
            {
                using Process p = Process.GetProcessById(Id);
                if (!p.HasExited)
                {
                    p.Kill(entireProcessTree: true);
                    return;
                }
            }
            catch
            {
                // Fall back to direct handle termination if Process lookup races or fails.
            }
            if (_hProcess != IntPtr.Zero)
            {
                try { TerminateProcess(_hProcess, 1); } catch { }
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            try { StdOut.Dispose(); } catch { }
            try { StdErr.Dispose(); } catch { }
            IntPtr h = _hProcess;
            _hProcess = IntPtr.Zero;
            if (h != IntPtr.Zero)
            {
                try { CloseHandle(h); } catch { }
            }
        }
    }

    public static SpawnedProcess Launch(
        string fileName,
        IReadOnlyList<string> arguments,
        string workingDirectory,
        IDictionary<string, string?>? envOverrides = null,
        IReadOnlyCollection<string>? envRemove = null)
    {
        SECURITY_ATTRIBUTES sa = new SECURITY_ATTRIBUTES
        {
            nLength = Marshal.SizeOf<SECURITY_ATTRIBUTES>(),
            lpSecurityDescriptor = IntPtr.Zero,
            bInheritHandle = true,
        };

        SafeFileHandle? outRead = null, outWrite = null, errRead = null, errWrite = null, nulIn = null;
        IntPtr attrList = IntPtr.Zero;
        bool attrInitialized = false;
        GCHandle handleListPin = default;
        GCHandle envPin = default;

        try
        {
            if (!CreatePipe(out outRead, out outWrite, ref sa, 0))
            {
                throw new IOException($"CreatePipe(stdout) failed (win32={Marshal.GetLastWin32Error()})");
            }
            if (!SetHandleInformation(outRead, HANDLE_FLAG_INHERIT, 0))
            {
                throw new IOException($"SetHandleInformation(stdout read) failed (win32={Marshal.GetLastWin32Error()})");
            }
            if (!CreatePipe(out errRead, out errWrite, ref sa, 0))
            {
                throw new IOException($"CreatePipe(stderr) failed (win32={Marshal.GetLastWin32Error()})");
            }
            if (!SetHandleInformation(errRead, HANDLE_FLAG_INHERIT, 0))
            {
                throw new IOException($"SetHandleInformation(stderr read) failed (win32={Marshal.GetLastWin32Error()})");
            }

            nulIn = CreateFileW("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, ref sa, OPEN_EXISTING, 0, IntPtr.Zero);
            if (nulIn.IsInvalid)
            {
                throw new IOException($"CreateFileW(NUL) failed (win32={Marshal.GetLastWin32Error()})");
            }

            IntPtr[] allowedHandles = new IntPtr[]
            {
                nulIn.DangerousGetHandle(),
                outWrite.DangerousGetHandle(),
                errWrite.DangerousGetHandle(),
            };
            handleListPin = GCHandle.Alloc(allowedHandles, GCHandleType.Pinned);

            IntPtr listSize = IntPtr.Zero;
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref listSize);
            if (listSize == IntPtr.Zero)
            {
                throw new IOException($"InitializeProcThreadAttributeList(size) failed (win32={Marshal.GetLastWin32Error()})");
            }
            attrList = Marshal.AllocHGlobal(listSize);
            if (!InitializeProcThreadAttributeList(attrList, 1, 0, ref listSize))
            {
                throw new IOException($"InitializeProcThreadAttributeList failed (win32={Marshal.GetLastWin32Error()})");
            }
            attrInitialized = true;

            if (!UpdateProcThreadAttribute(
                attrList,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handleListPin.AddrOfPinnedObject(),
                (IntPtr)(allowedHandles.Length * IntPtr.Size),
                IntPtr.Zero,
                IntPtr.Zero))
            {
                throw new IOException($"UpdateProcThreadAttribute(HANDLE_LIST) failed (win32={Marshal.GetLastWin32Error()})");
            }

            STARTUPINFOEXW si = new STARTUPINFOEXW
            {
                StartupInfo = new STARTUPINFOW
                {
                    cb = Marshal.SizeOf<STARTUPINFOEXW>(),
                    dwFlags = STARTF_USESTDHANDLES,
                    hStdInput = nulIn.DangerousGetHandle(),
                    hStdOutput = outWrite.DangerousGetHandle(),
                    hStdError = errWrite.DangerousGetHandle(),
                },
                lpAttributeList = attrList,
            };

            byte[] envBytes = BuildUnicodeEnvironmentBlock(envOverrides, envRemove);
            envPin = GCHandle.Alloc(envBytes, GCHandleType.Pinned);
            StringBuilder cmdLine = BuildCommandLine(fileName, arguments);

            uint flags = CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT;
            if (!CreateProcessW(
                null,
                cmdLine,
                IntPtr.Zero,
                IntPtr.Zero,
                bInheritHandles: true,
                flags,
                envPin.AddrOfPinnedObject(),
                string.IsNullOrEmpty(workingDirectory) ? null : workingDirectory,
                ref si,
                out PROCESS_INFORMATION pi))
            {
                throw new IOException($"CreateProcessW({fileName}) failed (win32={Marshal.GetLastWin32Error()})");
            }

            if (pi.hThread != IntPtr.Zero)
            {
                CloseHandle(pi.hThread);
            }

            // Ownership of outRead and errRead transfers to SpawnedProcess; child-side write handles close in finally.
            SafeFileHandle ownOut = outRead;
            SafeFileHandle ownErr = errRead;
            outRead = null;
            errRead = null;
            return new SpawnedProcess(pi.dwProcessId, pi.hProcess, ownOut, ownErr);
        }
        finally
        {
            if (attrInitialized && attrList != IntPtr.Zero)
            {
                DeleteProcThreadAttributeList(attrList);
            }
            if (attrList != IntPtr.Zero)
            {
                Marshal.FreeHGlobal(attrList);
            }
            if (handleListPin.IsAllocated) handleListPin.Free();
            if (envPin.IsAllocated) envPin.Free();
            try { nulIn?.Dispose(); } catch { }
            try { outWrite?.Dispose(); } catch { }
            try { errWrite?.Dispose(); } catch { }
            try { outRead?.Dispose(); } catch { }
            try { errRead?.Dispose(); } catch { }
        }
    }

    private static byte[] BuildUnicodeEnvironmentBlock(
        IDictionary<string, string?>? overrides,
        IReadOnlyCollection<string>? remove)
    {
        SortedDictionary<string, string> env = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (DictionaryEntry de in System.Environment.GetEnvironmentVariables())
        {
            if (de.Key is string k && !string.IsNullOrEmpty(k) && de.Value is string v)
            {
                env[k] = v;
            }
        }
        if (remove != null)
        {
            foreach (string rk in remove)
            {
                if (!string.IsNullOrEmpty(rk))
                {
                    env.Remove(rk);
                }
            }
        }
        if (overrides != null)
        {
            foreach (KeyValuePair<string, string?> kv in overrides)
            {
                if (string.IsNullOrEmpty(kv.Key)) continue;
                if (kv.Value == null) env.Remove(kv.Key);
                else env[kv.Key] = kv.Value;
            }
        }

        StringBuilder sb = new StringBuilder(4096);
        foreach (KeyValuePair<string, string> kv in env)
        {
            sb.Append(kv.Key).Append('=').Append(kv.Value).Append('\0');
        }
        sb.Append('\0');
        return Encoding.Unicode.GetBytes(sb.ToString());
    }

    internal static StringBuilder BuildCommandLine(string fileName, IReadOnlyList<string> args)
    {
        StringBuilder sb = new StringBuilder(512);
        AppendQuotedArg(sb, fileName);
        for (int i = 0; i < args.Count; i++)
        {
            sb.Append(' ');
            AppendQuotedArg(sb, args[i]);
        }
        return sb;
    }

    private static void AppendQuotedArg(StringBuilder sb, string arg)
    {
        if (arg.Length == 0)
        {
            sb.Append("\"\"");
            return;
        }
        bool needQuotes = false;
        for (int i = 0; i < arg.Length; i++)
        {
            char c = arg[i];
            if (c is ' ' or '\t' or '\n' or '\v' or '"')
            {
                needQuotes = true;
                break;
            }
        }
        if (!needQuotes)
        {
            sb.Append(arg);
            return;
        }
        sb.Append('"');
        int backslashes = 0;
        for (int i = 0; i < arg.Length; i++)
        {
            char c = arg[i];
            if (c == '\\')
            {
                backslashes++;
            }
            else if (c == '"')
            {
                sb.Append('\\', backslashes * 2 + 1);
                sb.Append('"');
                backslashes = 0;
            }
            else
            {
                if (backslashes > 0)
                {
                    sb.Append('\\', backslashes);
                    backslashes = 0;
                }
                sb.Append(c);
            }
        }
        if (backslashes > 0)
        {
            sb.Append('\\', backslashes * 2);
        }
        sb.Append('"');
    }
}
