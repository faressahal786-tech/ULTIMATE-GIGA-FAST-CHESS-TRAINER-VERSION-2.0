// OS helpers: paths, files, processes and time (Windows).
//
// Strings are UTF-8; every Win32 call goes through a UTF-8 -> UTF-16
// conversion and uses the wide API, so non-ASCII paths and environment
// variables work. windows.h stays inside this file.

#include "ps/util.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <string>

namespace ps {
namespace {

// -- string / encoding helpers ------------------------------------------

std::wstring widen(const std::string& utf8)
{
    if (utf8.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, utf8.data(),
                                        static_cast<int>(utf8.size()), nullptr, 0);
    if (size <= 0) return {};
    std::wstring out(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()),
                        out.data(), size);
    return out;
}

std::string narrow(const std::wstring& wide)
{
    if (wide.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, wide.data(),
                                        static_cast<int>(wide.size()), nullptr, 0,
                                        nullptr, nullptr);
    if (size <= 0) return {};
    std::string out(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
                        out.data(), size, nullptr, nullptr);
    return out;
}

bool is_sep(char c)
{
    return c == '/' || c == '\\';
}

// Case-insensitive ASCII suffix test (Windows file names are
// case-insensitive, so ".psw" also matches "shard.PSW").
bool ends_with_ci(const std::string& text, const std::string& suffix)
{
    if (suffix.size() > text.size()) return false;
    const std::size_t offset = text.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const auto a = static_cast<unsigned char>(text[offset + i]);
        const auto b = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

// Quotes one argument for the Windows command line (the rules
// CommandLineToArgvW and the MSVC runtime use).
std::string quote_arg(const std::string& arg)
{
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) {
        return arg;
    }
    std::string out = "\"";
    std::size_t backslashes = 0;
    for (const char c : arg) {
        if (c == '\\') {
            ++backslashes;
            continue;
        }
        if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(backslashes, '\\');
            out.push_back(c);
        }
        backslashes = 0;
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
}

// -- file handle helpers ------------------------------------------------

DWORD file_attributes(const std::string& path)
{
    return GetFileAttributesW(widen(path).c_str());
}

bool write_all(HANDLE handle, std::string_view data)
{
    std::size_t offset = 0;
    while (offset < data.size()) {
        const DWORD chunk = static_cast<DWORD>(
            std::min<std::size_t>(data.size() - offset, 1u << 30));
        DWORD written = 0;
        if (!WriteFile(handle, data.data() + offset, chunk, &written, nullptr) ||
            written == 0) {
            return false;
        }
        offset += written;
    }
    return true;
}

void read_all(HANDLE handle, std::string& out)
{
    char buffer[65536];
    for (;;) {
        DWORD got = 0;
        if (!ReadFile(handle, buffer, sizeof(buffer), &got, nullptr)) break;
        if (got == 0) break;
        out.append(buffer, got);
    }
}

HANDLE open_null(bool for_write, SECURITY_ATTRIBUTES& sa)
{
    return CreateFileW(L"NUL", for_write ? GENERIC_WRITE : GENERIC_READ,
                       FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL, nullptr);
}

// Redirect target for spawn_process: append to the file, or NUL when the
// path is empty.
HANDLE open_output(const std::string& path, SECURITY_ATTRIBUTES& sa)
{
    if (path.empty()) return open_null(true, sa);
    const std::string dir = path_dirname(path);
    if (!dir.empty()) make_dirs(dir);
    const std::wstring wide = widen(path);
    return CreateFileW(wide.c_str(), FILE_APPEND_DATA,
                       FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS,
                       FILE_ATTRIBUTE_NORMAL, nullptr);
}

// Shared CreateProcess call: `command_line` is already quoted.
bool start_process(const std::string& command_line, const std::string& work_dir,
                   STARTUPINFOW& startup, PROCESS_INFORMATION& process)
{
    std::vector<wchar_t> cmd(command_line.begin(), command_line.end());
    cmd.push_back(L'\0');
    const std::wstring wide_work_dir = widen(work_dir);
    return CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                          CREATE_NO_WINDOW, nullptr,
                          work_dir.empty() ? nullptr : wide_work_dir.c_str(),
                          &startup, &process) != FALSE;
}

}  // namespace

// -- paths ---------------------------------------------------------------

std::string path_join(const std::string& a, const std::string& b)
{
    if (a.empty()) return b;
    if (b.empty()) return a;
    const bool a_sep = is_sep(a.back());
    const bool b_sep = is_sep(b.front());
    if (a_sep && b_sep) return a + b.substr(1);
    if (a_sep || b_sep) return a + b;
    return a + '\\' + b;
}

std::string path_dirname(const std::string& path)
{
    std::string trimmed = path;
    while (trimmed.size() > 1 && is_sep(trimmed.back())) trimmed.pop_back();
    if (trimmed.size() == 2 && trimmed[1] == ':') return trimmed + '\\';
    const std::size_t pos = trimmed.find_last_of("/\\");
    if (pos == std::string::npos) return {};
    std::string head = trimmed.substr(0, pos);
    if (head.empty()) return trimmed.substr(0, 1);              // "/x" -> "/"
    if (head.size() == 2 && head[1] == ':') return head + '\\';  // "C:\x" -> "C:\"
    return head;
}

std::string path_filename(const std::string& path)
{
    std::string trimmed = path;
    while (trimmed.size() > 1 && is_sep(trimmed.back())) trimmed.pop_back();
    const std::size_t pos = trimmed.find_last_of("/\\");
    if (pos == std::string::npos) return trimmed;
    return trimmed.substr(pos + 1);
}

std::string path_stem(const std::string& path)
{
    const std::string name = path_filename(path);
    const std::size_t pos = name.find_last_of('.');
    if (pos == std::string::npos || pos == 0) return name;
    return name.substr(0, pos);
}

bool file_exists(const std::string& path)
{
    const DWORD attrs = file_attributes(path);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

bool dir_exists(const std::string& path)
{
    const DWORD attrs = file_attributes(path);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool make_dirs(const std::string& path)
{
    if (path.empty()) return false;
    std::wstring wide = widen(path);
    std::replace(wide.begin(), wide.end(), L'/', L'\\');
    while (wide.size() > 3 && wide.back() == L'\\') wide.pop_back();
    for (std::size_t i = 1; i <= wide.size(); ++i) {
        if (i != wide.size() && wide[i] != L'\\') continue;
        const std::wstring part = wide.substr(0, i);
        if (part.back() == L':') continue;  // bare drive letter
        if (!CreateDirectoryW(part.c_str(), nullptr) &&
            GetLastError() != ERROR_ALREADY_EXISTS) {
            return false;
        }
    }
    return dir_exists(path);
}

std::string temp_dir()
{
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length =
            GetTempPathW(static_cast<DWORD>(buffer.size()), buffer.data());
        if (length == 0) return ".";
        if (length < buffer.size()) {
            buffer.resize(length);
            break;
        }
        buffer.resize(length + 1);
    }
    while (!buffer.empty() && is_sep(static_cast<char>(buffer.back()))) {
        buffer.pop_back();
    }
    return narrow(buffer);
}

std::vector<std::string> list_files(const std::string& dir,
                                   const std::string& extension)
{
    std::vector<std::string> files;
    if (dir.empty()) return files;
    const std::wstring pattern = widen(path_join(dir, "*"));
    WIN32_FIND_DATAW entry{};
    HANDLE search = FindFirstFileW(pattern.c_str(), &entry);
    if (search == INVALID_HANDLE_VALUE) return files;
    do {
        if ((entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) continue;
        const std::string name = narrow(entry.cFileName);
        if (!extension.empty() && !ends_with_ci(name, extension)) continue;
        files.push_back(path_join(dir, name));
    } while (FindNextFileW(search, &entry));
    FindClose(search);
    std::sort(files.begin(), files.end());
    return files;
}

// -- files ---------------------------------------------------------------

bool read_file(const std::string& path, std::string& out)
{
    const HANDLE handle =
        CreateFileW(widen(path).c_str(), GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return false;
    std::string data;
    LARGE_INTEGER size{};
    if (GetFileSizeEx(handle, &size) && size.QuadPart > 0) {
        data.reserve(static_cast<std::size_t>(size.QuadPart));
    }
    char buffer[65536];
    bool ok = true;
    for (;;) {
        DWORD got = 0;
        if (!ReadFile(handle, buffer, sizeof(buffer), &got, nullptr)) {
            if (GetLastError() != ERROR_HANDLE_EOF) ok = false;
            break;
        }
        if (got == 0) break;
        data.append(buffer, got);
    }
    CloseHandle(handle);
    if (!ok) return false;
    out = std::move(data);
    return true;
}

bool write_file(const std::string& path, std::string_view data)
{
    const std::string dir = path_dirname(path);
    if (!dir.empty()) make_dirs(dir);
    const HANDLE handle =
        CreateFileW(widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                    nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return false;
    const bool ok = write_all(handle, data);
    CloseHandle(handle);
    return ok;
}

bool write_file_atomic(const std::string& path, std::string_view data)
{
    static std::atomic<unsigned> counter{0};
    const std::string temp = path + ".tmp" +
                            std::to_string(GetCurrentProcessId()) + "_" +
                            std::to_string(counter.fetch_add(1));
    if (!write_file(temp, data)) return false;
    const std::wstring from = widen(temp);
    const std::wstring to = widen(path);
    if (!MoveFileExW(from.c_str(), to.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(from.c_str());
        return false;
    }
    return true;
}

bool append_file(const std::string& path, std::string_view data)
{
    const HANDLE handle =
        CreateFileW(widen(path).c_str(), FILE_APPEND_DATA,
                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return false;
    const bool ok = write_all(handle, data);
    CloseHandle(handle);
    return ok;
}

bool append_line(const std::string& path, std::string_view line)
{
    std::string data(line);
    data.push_back('\n');
    return append_file(path, data);
}

bool remove_file(const std::string& path)
{
    return DeleteFileW(widen(path).c_str()) != 0;
}

bool rename_file(const std::string& from, const std::string& to)
{
    return MoveFileExW(widen(from).c_str(), widen(to).c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

bool copy_file(const std::string& from, const std::string& to)
{
    return CopyFileW(widen(from).c_str(), widen(to).c_str(), FALSE) != 0;
}

// -- processes -----------------------------------------------------------

ProcessResult run_process(const std::string& command_line,
                          const std::string& work_dir)
{
    ProcessResult result;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE read_pipe = nullptr;
    HANDLE write_pipe = nullptr;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0)) return result;
    SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

    HANDLE null_in = open_null(false, sa);

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = null_in;
    startup.hStdOutput = write_pipe;
    startup.hStdError = write_pipe;  // stdout + stderr share one stream

    PROCESS_INFORMATION process{};
    const bool started = start_process(command_line, work_dir, startup, process);

    CloseHandle(write_pipe);
    if (null_in != INVALID_HANDLE_VALUE) CloseHandle(null_in);

    if (!started) {
        CloseHandle(read_pipe);
        return result;  // exit_code stays -1
    }
    CloseHandle(process.hThread);

    read_all(read_pipe, result.output);  // drains the pipe: no wait deadlock
    CloseHandle(read_pipe);

    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 0;
    if (GetExitCodeProcess(process.hProcess, &code)) {
        result.exit_code = static_cast<int>(code);
    }
    CloseHandle(process.hProcess);
    return result;
}

ProcessResult run_process(const std::vector<std::string>& args,
                          const std::string& work_dir)
{
    std::string command_line;
    for (const std::string& arg : args) {
        if (!command_line.empty()) command_line += ' ';
        command_line += quote_arg(arg);
    }
    return run_process(command_line, work_dir);
}

bool spawn_process(const std::string& exe, const std::vector<std::string>& args,
                   const std::string& work_dir, const std::string& stdout_path,
                   const std::string& stderr_path, Child& child)
{
    child = Child{};

    std::string command_line = quote_arg(exe);
    for (const std::string& arg : args) {
        command_line += ' ';
        command_line += quote_arg(arg);
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    const HANDLE out = open_output(stdout_path, sa);
    const HANDLE err = open_output(stderr_path, sa);
    const HANDLE in = open_null(false, sa);
    if (out == INVALID_HANDLE_VALUE || err == INVALID_HANDLE_VALUE ||
        in == INVALID_HANDLE_VALUE) {
        if (out != INVALID_HANDLE_VALUE) CloseHandle(out);
        if (err != INVALID_HANDLE_VALUE) CloseHandle(err);
        if (in != INVALID_HANDLE_VALUE) CloseHandle(in);
        return false;
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = in;
    startup.hStdOutput = out;
    startup.hStdError = err;

    PROCESS_INFORMATION process{};
    const bool started = start_process(command_line, work_dir, startup, process);

    CloseHandle(out);
    CloseHandle(err);
    CloseHandle(in);
    if (!started) return false;

    CloseHandle(process.hThread);
    child.process_handle = reinterpret_cast<std::uintptr_t>(process.hProcess);
    child.pid = static_cast<std::uint32_t>(process.dwProcessId);
    return true;
}

int wait_child(Child& child, int timeout_ms)
{
    const HANDLE handle = reinterpret_cast<HANDLE>(child.process_handle);
    if (handle == nullptr) return -1;
    const DWORD timeout = timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms);
    if (WaitForSingleObject(handle, timeout) != WAIT_OBJECT_0) return -1;
    DWORD code = 0;
    if (!GetExitCodeProcess(handle, &code)) return -1;
    return static_cast<int>(code);
}

bool is_child_running(Child& child)
{
    const HANDLE handle = reinterpret_cast<HANDLE>(child.process_handle);
    return handle != nullptr && WaitForSingleObject(handle, 0) == WAIT_TIMEOUT;
}

bool kill_process_tree(std::uint32_t pid)
{
    if (pid == 0) return false;
    const ProcessResult result =
        run_process("taskkill /T /F /PID " + std::to_string(pid));
    if (result.exit_code == 0) return true;
    // Fallback: the process may have exited between the check and taskkill,
    // or taskkill may be unavailable. Terminate it directly if it still exists.
    const HANDLE handle = OpenProcess(PROCESS_TERMINATE, FALSE, pid);
    if (handle == nullptr) {
        // ERROR_INVALID_PARAMETER means there is no such process: already gone.
        return GetLastError() == ERROR_INVALID_PARAMETER;
    }
    const BOOL ok = TerminateProcess(handle, 1);
    CloseHandle(handle);
    return ok != 0;
}

void close_child(Child& child)
{
    const HANDLE handle = reinterpret_cast<HANDLE>(child.process_handle);
    if (handle != nullptr) CloseHandle(handle);
    child = Child{};
}

// -- time ----------------------------------------------------------------

double monotonic_seconds()
{
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

double unix_time()
{
    using clock = std::chrono::system_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void sleep_seconds(double seconds)
{
    if (seconds <= 0.0) return;
    ::Sleep(static_cast<DWORD>(seconds * 1000.0 + 0.5));
}

void sleep_ms(int milliseconds)
{
    if (milliseconds > 0) ::Sleep(static_cast<DWORD>(milliseconds));
}

std::int64_t now_epoch()
{
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

std::string format_timestamp(double unix_seconds)
{
    if (!std::isfinite(unix_seconds)) return {};
    const std::time_t when = static_cast<std::time_t>(unix_seconds);
    const std::tm* utc = std::gmtime(&when);
    if (utc == nullptr) return {};
    const std::tm value = *utc;  // gmtime returns a shared buffer
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  value.tm_year + 1900, value.tm_mon + 1, value.tm_mday,
                  value.tm_hour, value.tm_min, value.tm_sec);
    return buffer;
}

std::string format_duration(double seconds)
{
    if (!(seconds > 0.0)) return "0ms";  // also catches NaN
    char buffer[64];
    if (seconds < 0.9995) {
        std::snprintf(buffer, sizeof(buffer), "%ldms",
                      std::lround(seconds * 1000.0));
    } else if (seconds < 59.95) {
        std::snprintf(buffer, sizeof(buffer), "%.1fs", seconds);
    } else if (seconds < 3599.95) {
        const int minutes = static_cast<int>(seconds / 60.0);
        std::snprintf(buffer, sizeof(buffer), "%dm%04.1fs", minutes,
                      seconds - minutes * 60.0);
    } else {
        const int hours = static_cast<int>(seconds / 3600.0);
        const int minutes = static_cast<int>((seconds - hours * 3600.0) / 60.0);
        std::snprintf(buffer, sizeof(buffer), "%dh%02dm%04.1fs", hours, minutes,
                      seconds - hours * 3600.0 - minutes * 60.0);
    }
    return buffer;
}

// -- environment ---------------------------------------------------------

std::string get_env(const std::string& name)
{
    const std::wstring wide_name = widen(name);
    const DWORD needed = GetEnvironmentVariableW(wide_name.c_str(), nullptr, 0);
    if (needed == 0) return {};
    std::wstring value(needed, L'\0');
    const DWORD length =
        GetEnvironmentVariableW(wide_name.c_str(), value.data(), needed);
    if (length == 0 || length >= needed) return {};
    value.resize(length);
    return narrow(value);
}

std::string executable_dir()
{
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length =
            GetModuleFileNameW(nullptr, buffer.data(),
                               static_cast<DWORD>(buffer.size()));
        if (length == 0) return {};
        if (length < buffer.size()) {
            buffer.resize(length);
            break;
        }
        buffer.resize(buffer.size() * 2);
    }
    const std::size_t sep = buffer.find_last_of(L"\\/");
    if (sep == std::wstring::npos) return narrow(buffer);
    buffer.resize(sep == 0 ? 1 : sep);
    return narrow(buffer);
}

}  // namespace ps
