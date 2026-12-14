// When the engine crashes, write a minidump so the crash can be traced to a line of code, and say
// so on stdout (the Strata app copies the engine's output into engine.log). Strata passes
// --dump-dir <settings>/logs/engine-dumps. Windows only; elsewhere this does nothing.
#ifdef _WIN32
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #define WIN32_LEAN_AND_MEAN
 #include <windows.h>
 #include <dbghelp.h>
 #pragma comment (lib, "dbghelp.lib")
#endif
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <exception>
#include <string>

#ifdef _WIN32
namespace
{
    wchar_t dumpFolder[MAX_PATH] = {};
    volatile LONG writing = 0;

    void writeDump (EXCEPTION_POINTERS* info, const char* why)
    {
        if (InterlockedExchange (&writing, 1) != 0)
            return;                                 // one dump per crash, even if several threads fault

        SYSTEMTIME t;
        GetLocalTime (&t);
        wchar_t path[MAX_PATH * 2];
        swprintf (path, sizeof (path) / sizeof (path[0]),
                  L"%ls\\strata_audio_server-%04d%02d%02d-%02d%02d%02d-%lu.dmp",
                  dumpFolder, t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond,
                  GetCurrentProcessId());

        HANDLE file = CreateFileW (path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        bool ok = false;
        if (file != INVALID_HANDLE_VALUE)
        {
            MINIDUMP_EXCEPTION_INFORMATION exception {};
            exception.ThreadId = GetCurrentThreadId();
            exception.ExceptionPointers = info;
            exception.ClientPointers = FALSE;
            const auto type = (MINIDUMP_TYPE) (MiniDumpNormal | MiniDumpWithThreadInfo
                                               | MiniDumpWithIndirectlyReferencedMemory
                                               | MiniDumpWithUnloadedModules);
            ok = MiniDumpWriteDump (GetCurrentProcess(), GetCurrentProcessId(), file, type,
                                    info != nullptr ? &exception : nullptr, nullptr, nullptr) != FALSE;
            CloseHandle (file);
        }
        const DWORD code = info != nullptr && info->ExceptionRecord != nullptr ? info->ExceptionRecord->ExceptionCode : 0;
        std::printf ("CRASH %s code=0x%08lX dump=%ls\n", why, (unsigned long) code, ok ? path : L"(could not be written)");
        std::fflush (stdout);
    }

    LONG WINAPI onUnhandledException (EXCEPTION_POINTERS* info)
    {
        writeDump (info, "unhandled-exception");
        return EXCEPTION_EXECUTE_HANDLER;           // the process ends with the exception's code
    }

    // std::terminate (an uncaught C++ exception) and abort() do not reach the filter above: raise
    // a real exception from here so the dump has this thread's stack, then stop.
    [[noreturn]] void dumpAndExit (const char* why)
    {
        __try
        {
            RaiseException (0xE0000001, EXCEPTION_NONCONTINUABLE, 0, nullptr);
        }
        __except (writeDump (GetExceptionInformation(), why), EXCEPTION_EXECUTE_HANDLER)
        {
        }
        std::_Exit (3);
    }

    void onTerminate()            { dumpAndExit ("terminate"); }
    void onAbort (int)            { dumpAndExit ("abort"); }
    void onPureCall()             { dumpAndExit ("pure-virtual-call"); }
    void onInvalidParameter (const wchar_t*, const wchar_t*, const wchar_t*, unsigned int, uintptr_t)
                                  { dumpAndExit ("invalid-parameter"); }
}
#endif

void installCrashDumps (const std::string& folderUtf8)
{
#ifdef _WIN32
    if (folderUtf8.empty())
        return;
    const int n = MultiByteToWideChar (CP_UTF8, 0, folderUtf8.c_str(), -1, dumpFolder, MAX_PATH);
    if (n <= 0)
        return;
    CreateDirectoryW (dumpFolder, nullptr);
    SetUnhandledExceptionFilter (onUnhandledException);
    std::set_terminate (onTerminate);
    _set_purecall_handler (onPureCall);
    _set_invalid_parameter_handler (onInvalidParameter);
    std::signal (SIGABRT, onAbort);
    // Without this the CRT's own abort() dialog / Watson report comes first.
    _set_abort_behavior (0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#else
    (void) folderUtf8;
#endif
}
