// Exit the server if the Strata app's process disappears without closing the
// socket, so the audio device is never left held. Windows only.
#ifdef _WIN32
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #define WIN32_LEAN_AND_MEAN
 #include <windows.h>
#endif
#include <chrono>
#include <cstdlib>
#include <thread>

void watchParentProcess (unsigned long parentPid)
{
#ifdef _WIN32
    if (parentPid == 0) return;
    std::thread ([parentPid]
    {
        HANDLE h = OpenProcess (SYNCHRONIZE, FALSE, (DWORD) parentPid);
        if (h == nullptr) std::_Exit (0);
        WaitForSingleObject (h, INFINITE);
        CloseHandle (h);
        std::this_thread::sleep_for (std::chrono::seconds (1));
        std::_Exit (0);
    }).detach();
#else
    (void) parentPid;
#endif
}
