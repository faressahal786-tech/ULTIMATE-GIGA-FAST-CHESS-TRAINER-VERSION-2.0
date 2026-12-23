#pragma once

// Small operating-system helpers: paths, files, processes and time.
// Windows headers (windows.h) stay inside util.cpp, so this header is safe
// to include from any module or test.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ps {

// -- paths ---------------------------------------------------------------
std::string path_join(const std::string& a, const std::string& b);
std::string path_dirname(const std::string& path);
std::string path_filename(const std::string& path);
std::string path_stem(const std::string& path);

bool file_exists(const std::string& path);
bool dir_exists(const std::string& path);
bool make_dirs(const std::string& path);

// The OS temp directory (UTF-8, no trailing separator).
std::string temp_dir();

// Full paths of the files directly inside `dir` whose name ends with
// `extension` (all files when empty), sorted by name.
std::vector<std::string> list_files(const std::string& dir,
                                   const std::string& extension = "");

// -- files ---------------------------------------------------------------
bool read_file(const std::string& path, std::string& out);
// Creates missing parent directories; replaces the file.
bool write_file(const std::string& path, std::string_view data);
// Temp file in the same directory + atomic replace (readers never see a
// half-written document).
bool write_file_atomic(const std::string& path, std::string_view data);
bool append_file(const std::string& path, std::string_view data);
// Appends `line` followed by "\n".
bool append_line(const std::string& path, std::string_view line);
bool remove_file(const std::string& path);
bool rename_file(const std::string& from, const std::string& to);
bool copy_file(const std::string& from, const std::string& to);

// -- processes -----------------------------------------------------------
struct ProcessResult {
    int exit_code = -1;  // -1 when the process could not be started
    std::string output;  // combined stdout + stderr
};

// Runs a command line through CreateProcess with redirected output and
// waits for it. Empty `work_dir` means the current directory.
ProcessResult run_process(const std::string& command_line,
                          const std::string& work_dir = "");
// Same, quoting each argument for the Windows command line.
ProcessResult run_process(const std::vector<std::string>& args,
                          const std::string& work_dir = "");

// A long-running child process whose stdout/stderr go to files.
struct Child {
    std::uintptr_t process_handle = 0;  // Win32 process HANDLE, opaque here
    std::uint32_t pid = 0;
};

// Starts `exe args...` with stdin from NUL and stdout/stderr appended to the
// given files (an empty path discards that stream). Returns false when the
// process could not be started.
bool spawn_process(const std::string& exe, const std::vector<std::string>& args,
                   const std::string& work_dir, const std::string& stdout_path,
                   const std::string& stderr_path, Child& child);

// Waits up to timeout_ms (< 0: forever); returns the exit code or -1 on
// timeout. The handle stays valid, so it can be waited on again.
int wait_child(Child& child, int timeout_ms);
bool is_child_running(Child& child);
// taskkill /T /F: kills the process and everything it started.
bool kill_process_tree(std::uint32_t pid);
// Closes the process handle; call after wait_child/kill_process_tree.
void close_child(Child& child);

// -- time ----------------------------------------------------------------
double monotonic_seconds();  // steady clock, for durations
double unix_time();          // wall clock since the epoch
void sleep_seconds(double seconds);
void sleep_ms(int milliseconds);
std::int64_t now_epoch();  // whole seconds since the Unix epoch
// UTC ISO-8601: "2026-12-23T14:05:01Z".
std::string format_timestamp(double unix_seconds);
std::string format_duration(double seconds);  // "1h02m03.4s", "12.3s", "850ms"

// -- environment ---------------------------------------------------------
std::string get_env(const std::string& name);
std::string executable_dir();

}  // namespace ps
