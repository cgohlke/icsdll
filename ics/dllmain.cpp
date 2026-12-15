/**
 * @file dllmain.cpp
 * @brief Entry point of the ICS DLL.
 */

#define WIN32_LEAN_AND_MEAN  // Exclude rarely-used stuff from Windows headers

#define _WIN32_WINNT 0x0603  // Target Windows 8.1 (minimum for Python 3.9+)

#include <SDKDDKVer.h>

#include <windows.h>  // Windows Header Files

/**
 * @brief DLL entry point.
 *
 * Disables thread attach and detach notifications on process attach.
 *
 * @param[in] hModule Handle to DLL module.
 * @param[in] ul_reason_for_call Reason for calling function.
 * @return TRUE.
 */
BOOL APIENTRY
DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID /*lpReserved*/)
{
    switch (ul_reason_for_call) {
        case DLL_PROCESS_ATTACH:
            DisableThreadLibraryCalls(hModule);
            break;
        case DLL_THREAD_ATTACH:
        case DLL_THREAD_DETACH:
        case DLL_PROCESS_DETACH:
            break;
    }
    return TRUE;
}
