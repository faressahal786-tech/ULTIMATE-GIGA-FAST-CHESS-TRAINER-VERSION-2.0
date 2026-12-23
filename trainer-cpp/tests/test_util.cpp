// Tests for ps/util.hpp: path helpers, file IO, process control and time.

#include "ps/check.hpp"
#include "ps/util.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <process.h>
#include <string>
#include <vector>

namespace {

std::string lower(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool contains(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

bool ends_with(const std::string& text, const std::string& suffix)
{
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Fresh scratch directory under the OS temp dir; delete with
// remove_scratch_dir when the test is done.
std::string make_scratch_dir(const std::string& tag)
{
    static int counter = 0;
    // pid + high-resolution clock: unique even when several test processes
    // start in the same second (parallel agent builds).
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string dir = ps::path_join(
        ps::temp_dir(), "ps_util_test_" + tag + "_" +
                            std::to_string(ps::now_epoch()) + "_" +
                            std::to_string(static_cast<long long>(_getpid())) + "_" +
                            std::to_string(ticks) + "_" +
                            std::to_string(counter++));
    ps::make_dirs(dir);
    return dir;
}

void remove_scratch_dir(const std::string& dir)
{
    std::error_code error;
    std::filesystem::remove_all(dir, error);
}

// -- paths ---------------------------------------------------------------

void path_helpers()
{
    CHECK_EQ(ps::path_join("a", "b"), std::string("a\\b"));
    CHECK_EQ(ps::path_join("a\\", "b"), std::string("a\\b"));
    CHECK_EQ(ps::path_join("a/", "/b"), std::string("a/b"));
    CHECK_EQ(ps::path_join("a", "b/"), std::string("a\\b/"));
    CHECK_EQ(ps::path_join("", "b"), std::string("b"));
    CHECK_EQ(ps::path_join("a", ""), std::string("a"));

    CHECK_EQ(ps::path_dirname("C:\\x\\y\\file.psw"), std::string("C:\\x\\y"));
    CHECK_EQ(ps::path_dirname("file.txt"), std::string(""));
    CHECK_EQ(ps::path_dirname("C:\\x"), std::string("C:\\"));
    CHECK_EQ(ps::path_dirname("C:\\x\\y\\"), std::string("C:\\x"));

    CHECK_EQ(ps::path_filename("C:\\x\\y\\file.psw"), std::string("file.psw"));
    CHECK_EQ(ps::path_filename("C:\\x\\y\\"), std::string("y"));
    CHECK_EQ(ps::path_filename("plain.txt"), std::string("plain.txt"));

    CHECK_EQ(ps::path_stem("C:\\x\\file.tar.psw"), std::string("file.tar"));
    CHECK_EQ(ps::path_stem("noext"), std::string("noext"));
    CHECK_EQ(ps::path_stem(".gitignore"), std::string(".gitignore"));
}

// -- files ---------------------------------------------------------------

void file_roundtrip()
{
    const std::string dir = make_scratch_dir("files");
    CHECK(ps::dir_exists(dir));
    CHECK(ps::make_dirs(dir));  // idempotent

    const std::string path = ps::path_join(dir, "blob.bin");
    std::string binary("he\0llo", 6);  // embedded NUL: the IO must be binary-safe
    binary.push_back('\x01');
    binary.push_back('\xFF');

    CHECK(ps::write_file(path, binary));
    CHECK(ps::file_exists(path));
    CHECK(!ps::dir_exists(path));

    std::string read;
    CHECK(ps::read_file(path, read));
    CHECK_EQ(read.size(), binary.size());
    CHECK(read == binary);

    CHECK(ps::append_file(path, " world"));
    CHECK(ps::read_file(path, read));
    CHECK(read == binary + " world");

    CHECK(ps::append_line(path, "line1"));
    CHECK(ps::append_line(path, "line2"));
    CHECK(ps::read_file(path, read));
    CHECK(ends_with(read, "line1\nline2\n"));

    const std::string atomic = ps::path_join(dir, "atomic.txt");
    CHECK(ps::write_file_atomic(atomic, "atomic"));
    CHECK(ps::read_file(atomic, read));
    CHECK_EQ(read, std::string("atomic"));

    const std::string renamed = ps::path_join(dir, "renamed.txt");
    CHECK(ps::rename_file(atomic, renamed));
    CHECK(!ps::file_exists(atomic));
    CHECK(ps::file_exists(renamed));

    const std::string copied = ps::path_join(dir, "copied.txt");
    CHECK(ps::copy_file(renamed, copied));
    CHECK(ps::read_file(copied, read));
    CHECK_EQ(read, std::string("atomic"));

    CHECK(ps::remove_file(copied));
    CHECK(!ps::file_exists(copied));
    CHECK(!ps::remove_file(copied));  // already gone

    // write_file creates missing parent directories.
    const std::string deep =
        ps::path_join(ps::path_join(ps::path_join(dir, "n1"), "n2"), "deep.bin");
    CHECK(ps::write_file(deep, "x"));
    CHECK(ps::file_exists(deep));

    // A failed read leaves the output untouched.
    std::string untouched = "untouched";
    CHECK(!ps::read_file(ps::path_join(dir, "missing.bin"), untouched));
    CHECK_EQ(untouched, std::string("untouched"));

    remove_scratch_dir(dir);
}

void list_files_filters_and_sorts()
{
    const std::string dir = make_scratch_dir("list");
    CHECK(ps::write_file(ps::path_join(dir, "b.txt"), "b"));
    CHECK(ps::write_file(ps::path_join(dir, "a.txt"), "a"));
    CHECK(ps::write_file(ps::path_join(dir, "c.dat"), "c"));
    CHECK(ps::write_file(ps::path_join(ps::path_join(dir, "sub"), "d.txt"), "d"));

    const std::vector<std::string> txt = ps::list_files(dir, ".txt");
    CHECK_EQ(txt.size(), std::size_t(2));
    if (txt.size() == 2) {
        CHECK_EQ(ps::path_filename(txt[0]), std::string("a.txt"));
        CHECK_EQ(ps::path_filename(txt[1]), std::string("b.txt"));
        CHECK_EQ(ps::path_dirname(txt[0]), dir);
    }
    CHECK_EQ(ps::list_files(dir).size(), std::size_t(3));   // sub/ excluded
    CHECK_EQ(ps::list_files(dir, ".TXT").size(), std::size_t(2));  // case-insensitive
    CHECK(ps::list_files(ps::path_join(dir, "missing")).empty());

    remove_scratch_dir(dir);
}

// -- time ----------------------------------------------------------------

void time_helpers()
{
    const double now = ps::unix_time();
    CHECK(now > 1700000000.0);  // after Nov 2023
    CHECK(now < 4102444800.0);  // before 2100

    const std::int64_t epoch = ps::now_epoch();
    const std::int64_t from_now = static_cast<std::int64_t>(now);
    CHECK(epoch - from_now >= -1 && epoch - from_now <= 1);

    CHECK_EQ(ps::format_timestamp(1700000000.0),
             std::string("2023-11-14T22:13:20Z"));
    const std::string stamp = ps::format_timestamp(now);
    CHECK_EQ(stamp.size(), std::size_t(20));
    CHECK(stamp.back() == 'Z');
    CHECK(stamp[10] == 'T');

    const double start = ps::monotonic_seconds();
    ps::sleep_ms(60);
    const double elapsed = ps::monotonic_seconds() - start;
    CHECK(elapsed >= 0.05);
    CHECK(elapsed < 5.0);

    CHECK_EQ(ps::format_duration(0.85), std::string("850ms"));
    CHECK_EQ(ps::format_duration(12.34), std::string("12.3s"));
    CHECK_EQ(ps::format_duration(125.4), std::string("2m05.4s"));
    CHECK_EQ(ps::format_duration(3723.4), std::string("1h02m03.4s"));
    CHECK_EQ(ps::format_duration(0.0), std::string("0ms"));
}

// -- processes -----------------------------------------------------------

void run_process_captures_output()
{
    ps::ProcessResult result = ps::run_process("cmd.exe /c echo hello");
    CHECK_EQ(result.exit_code, 0);
    CHECK(contains(result.output, "hello"));

    // The vector overload quotes arguments with spaces.
    result = ps::run_process({"cmd.exe", "/c", "echo", "hello world"});
    CHECK_EQ(result.exit_code, 0);
    CHECK(contains(result.output, "hello world"));

    result = ps::run_process("cmd.exe /c exit 7");
    CHECK_EQ(result.exit_code, 7);

    result = ps::run_process("definitely_not_a_real_program_xyz.exe");
    CHECK_EQ(result.exit_code, -1);

    const std::string dir = make_scratch_dir("cwd");
    result = ps::run_process({"cmd.exe", "/c", "cd"}, dir);
    CHECK_EQ(result.exit_code, 0);
    CHECK(contains(lower(result.output), lower(dir)));
    remove_scratch_dir(dir);
}

void spawn_process_redirects_output()
{
    const std::string dir = make_scratch_dir("spawn");
    const std::string out = ps::path_join(dir, "out.log");
    const std::string err = ps::path_join(dir, "err.log");

    ps::Child child;
    CHECK(ps::spawn_process("cmd.exe", {"/c", "echo hello"}, "", out, err, child));
    CHECK(child.pid != 0u);
    CHECK(child.process_handle != std::uintptr_t(0));

    CHECK_EQ(ps::wait_child(child, 20000), 0);
    CHECK(!ps::is_child_running(child));
    CHECK_EQ(ps::wait_child(child, 1000), 0);  // still readable after exit

    std::string content;
    CHECK(ps::read_file(out, content));
    CHECK(contains(content, "hello"));
    CHECK(ps::read_file(err, content));
    CHECK(content.empty());

    ps::close_child(child);
    CHECK_EQ(child.process_handle, std::uintptr_t(0));
    CHECK_EQ(child.pid, 0u);

    remove_scratch_dir(dir);
}

void kill_process_tree_stops_child()
{
    const std::string dir = make_scratch_dir("kill");
    ps::Child child;
    // ping -n 30 runs for ~29 s: far longer than this test.
    CHECK(ps::spawn_process("cmd.exe", {"/c", "ping", "-n", "30", "127.0.0.1"}, "",
                            ps::path_join(dir, "out.log"),
                            ps::path_join(dir, "err.log"), child));
    CHECK(child.pid != 0u);

    CHECK_EQ(ps::wait_child(child, 300), -1);  // timeout path
    CHECK(ps::is_child_running(child));

    const double start = ps::monotonic_seconds();
    CHECK(ps::kill_process_tree(child.pid));
    const int code = ps::wait_child(child, 5000);
    const double elapsed = ps::monotonic_seconds() - start;
    CHECK(code != -1);  // reaped, not another timeout
    CHECK(!ps::is_child_running(child));
    CHECK(elapsed < 10.0);

    ps::close_child(child);
    remove_scratch_dir(dir);
}

void spawn_process_rejects_missing_exe()
{
    ps::Child child;
    CHECK(!ps::spawn_process("definitely_not_a_real_program_xyz.exe", {}, "", "",
                             "", child));
    CHECK_EQ(child.pid, 0u);
    CHECK_EQ(child.process_handle, std::uintptr_t(0));
}

// -- environment ---------------------------------------------------------

void environment_helpers()
{
    CHECK(!ps::temp_dir().empty());
    CHECK(ps::dir_exists(ps::temp_dir()));
    CHECK(!ps::executable_dir().empty());
    CHECK(ps::dir_exists(ps::executable_dir()));
    CHECK(!ps::get_env("PATH").empty());
    CHECK(ps::get_env("PS_SURELY_NOT_SET_XYZ").empty());
}

}  // namespace

RUN_TEST(path_helpers)
RUN_TEST(file_roundtrip)
RUN_TEST(list_files_filters_and_sorts)
RUN_TEST(time_helpers)
RUN_TEST(run_process_captures_output)
RUN_TEST(spawn_process_redirects_output)
RUN_TEST(kill_process_tree_stops_child)
RUN_TEST(spawn_process_rejects_missing_exe)
RUN_TEST(environment_helpers)
