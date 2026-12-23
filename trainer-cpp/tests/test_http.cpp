// Tests for the dashboard HTTP server in src/http.cpp: routing through
// HttpServer::handle() without sockets (static files, path traversal, the
// JSON API) plus one end-to-end roundtrip over a real Winsock connection.

#include "ps/check.hpp"
#include "ps/http.hpp"
#include "ps/json.hpp"
#include "ps/metrics.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using namespace ps;

namespace fs = std::filesystem;

// Unique temporary directory per test; removed when the test ends.
struct TempRoot {
    fs::path path;

    TempRoot()
    {
        static unsigned counter = 0;
        const auto stamp =
            std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("ps-http-test-" +
                                           std::to_string(stamp) + "-" +
                                           std::to_string(counter++));
        fs::create_directories(path);
    }

    ~TempRoot()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    TempRoot(const TempRoot&) = delete;
    TempRoot& operator=(const TempRoot&) = delete;

    std::string str() const { return path.string(); }
};

void write_file(const fs::path& path, std::string_view text)
{
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

HttpRequest make_request(std::string method, std::string path,
                         std::string query = std::string(),
                         std::string body = std::string())
{
    HttpRequest request;
    request.method = std::move(method);
    request.path = std::move(path);
    request.query = std::move(query);
    request.body = std::move(body);
    return request;
}

std::size_t count_occurrences(const std::string& haystack, const std::string& needle)
{
    std::size_t count = 0;
    for (std::size_t pos = haystack.find(needle); pos != std::string::npos;
         pos = haystack.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}

// A dashboard directory plus a run directory, both empty and temporary.
struct Fixture {
    TempRoot root;
    fs::path dashboard;
    fs::path run;
    HttpServer server;

    Fixture()
        : dashboard(root.path / "dashboard"),
          run(root.path / "run"),
          server("127.0.0.1", 0, dashboard.string(), run.string())
    {
        fs::create_directories(dashboard);
        fs::create_directories(run);
    }
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

void url_decode_and_content_types()
{
    CHECK_EQ(url_decode("hello%20world"), std::string("hello world"));
    CHECK_EQ(url_decode("a+b"), std::string("a b"));
    CHECK_EQ(url_decode("%2e%2e%2fsecret"), std::string("../secret"));
    CHECK_EQ(url_decode("%2E%2E"), std::string(".."));
    CHECK_EQ(url_decode("%zz"), std::string("%zz"));   // malformed escape stays
    CHECK_EQ(url_decode("100%"), std::string("100%"));  // trailing '%' stays
    CHECK_EQ(url_decode(""), std::string(""));

    CHECK_EQ(content_type_for("index.html"),
             std::string("text/html; charset=utf-8"));
    CHECK_EQ(content_type_for("app.js"),
             std::string("text/javascript; charset=utf-8"));
    CHECK_EQ(content_type_for("style.CSS"),
             std::string("text/css; charset=utf-8"));  // extension is case-blind
    CHECK_EQ(content_type_for("state.json"),
             std::string("application/json; charset=utf-8"));
    CHECK_EQ(content_type_for("logo.svg"), std::string("image/svg+xml"));
    CHECK_EQ(content_type_for("icon.png"), std::string("image/png"));
    CHECK_EQ(content_type_for("notes.txt"),
             std::string("text/plain; charset=utf-8"));
    CHECK_EQ(content_type_for("weights.bin"),
             std::string("application/octet-stream"));
    CHECK_EQ(content_type_for("no-extension"),
             std::string("application/octet-stream"));
}

// ---------------------------------------------------------------------------
// static files
// ---------------------------------------------------------------------------

void static_files_and_content_types()
{
    Fixture fixture;
    write_file(fixture.dashboard / "index.html", "<html>index</html>");
    write_file(fixture.dashboard / "app.js", "console.log(1);");
    write_file(fixture.dashboard / "style.css", "body{}");
    write_file(fixture.dashboard / "sub" / "extra.txt", "extra");
    write_file(fixture.dashboard / "sub" / "index.html", "sub-index");

    const HttpResponse index = fixture.server.handle(make_request("GET", "/"));
    CHECK_EQ(index.status, 200);
    CHECK_EQ(index.content_type, std::string("text/html; charset=utf-8"));
    CHECK_EQ(index.body, std::string("<html>index</html>"));

    const HttpResponse explicit_index =
        fixture.server.handle(make_request("GET", "/index.html"));
    CHECK_EQ(explicit_index.status, 200);
    CHECK_EQ(explicit_index.body, index.body);

    const HttpResponse script = fixture.server.handle(make_request("GET", "/app.js"));
    CHECK_EQ(script.status, 200);
    CHECK_EQ(script.content_type, std::string("text/javascript; charset=utf-8"));
    CHECK_EQ(script.body, std::string("console.log(1);"));

    const HttpResponse style = fixture.server.handle(make_request("GET", "/style.css"));
    CHECK_EQ(style.status, 200);
    CHECK_EQ(style.content_type, std::string("text/css; charset=utf-8"));

    const HttpResponse text =
        fixture.server.handle(make_request("GET", "/sub/extra.txt"));
    CHECK_EQ(text.status, 200);
    CHECK_EQ(text.content_type, std::string("text/plain; charset=utf-8"));
    CHECK_EQ(text.body, std::string("extra"));

    // A directory serves its index.html (with or without a trailing slash).
    const HttpResponse directory =
        fixture.server.handle(make_request("GET", "/sub/"));
    CHECK_EQ(directory.status, 200);
    CHECK_EQ(directory.body, std::string("sub-index"));
    const HttpResponse directory_no_slash =
        fixture.server.handle(make_request("GET", "/sub"));
    CHECK_EQ(directory_no_slash.status, 200);
    CHECK_EQ(directory_no_slash.body, std::string("sub-index"));

    // HEAD is routed like GET; only the socket layer omits the body.
    const HttpResponse head = fixture.server.handle(make_request("HEAD", "/"));
    CHECK_EQ(head.status, 200);
    CHECK_EQ(head.body, index.body);
}

void missing_files_and_traversal_are_404()
{
    Fixture fixture;
    write_file(fixture.dashboard / "index.html", "<html>index</html>");
    write_file(fixture.root.path / "secret.txt", "TOP SECRET");

    const std::vector<std::string> rejected = {
        "/missing.html",
        "/../secret.txt",
        "/sub/../../secret.txt",
        "/..%2fsecret.txt",       // not decoded again by handle()
        "/%2e%2e/secret.txt",     // ditto
        "/C:/Windows/win.ini",    // drive letter
        "/..\\secret.txt",       // Windows separator
    };
    for (const std::string& path : rejected) {
        const HttpResponse response = fixture.server.handle(make_request("GET", path));
        CHECK_EQ(response.status, 404);
        CHECK(response.body.find("TOP SECRET") == std::string::npos);
    }

    // A NUL byte would truncate the path inside the Windows file APIs, so it
    // is rejected before touching the filesystem.
    const std::string with_nul("/index.html\0.png", 16);
    CHECK_EQ(fixture.server.handle(make_request("GET", with_nul)).status, 404);

    // Sanity check: the traversal target really is one level up.
    CHECK(fs::exists(fixture.root.path / "secret.txt"));
}

// ---------------------------------------------------------------------------
// JSON API
// ---------------------------------------------------------------------------

void api_state_merges_state_over_latest_metric()
{
    Fixture fixture;

    JsonObject metric;
    metric["iteration"] = JsonValue(1);
    metric["loss"] = JsonValue(0.5);
    metric["status"] = JsonValue("stale");
    append_metric(fixture.run.string(), metric);

    JsonObject state;
    state["status"] = JsonValue("running");
    state["gen"] = JsonValue(2);
    state["best_elo"] = JsonValue(123.5);
    write_state(fixture.run.string(), state);

    const HttpResponse response =
        fixture.server.handle(make_request("GET", "/api/state"));
    CHECK_EQ(response.status, 200);
    CHECK_EQ(response.content_type, std::string("application/json; charset=utf-8"));

    JsonObject merged;
    CHECK(parse_object(response.body, merged));
    CHECK_EQ(get_number(merged, "iteration"), 1.0);
    CHECK_NEAR(get_number(merged, "loss"), 0.5, 1e-9);
    CHECK_EQ(get_string(merged, "status"), std::string("running"));  // state wins
    CHECK_EQ(get_number(merged, "gen"), 2.0);
    CHECK_NEAR(get_number(merged, "best_elo"), 123.5, 1e-9);

    // No files at all: an empty JSON object, not an error.
    Fixture empty;
    const HttpResponse nothing =
        empty.server.handle(make_request("GET", "/api/state"));
    CHECK_EQ(nothing.status, 200);
    JsonObject parsed;
    CHECK(parse_object(nothing.body, parsed));
    CHECK(parsed.empty());
}

void api_metrics_limit()
{
    Fixture fixture;
    for (int i = 1; i <= 5; ++i) {
        JsonObject metric;
        metric["iteration"] = JsonValue(i);
        metric["tag"] = JsonValue("m" + std::to_string(i));
        append_metric(fixture.run.string(), metric);
    }

    const HttpResponse limited =
        fixture.server.handle(make_request("GET", "/api/metrics", "limit=2"));
    CHECK_EQ(limited.status, 200);
    CHECK_EQ(limited.content_type, std::string("application/json; charset=utf-8"));
    CHECK(limited.body.front() == '[');
    CHECK_EQ(count_occurrences(limited.body, "\"iteration\""), 2);
    CHECK(limited.body.find("\"m4\"") != std::string::npos);
    CHECK(limited.body.find("\"m5\"") != std::string::npos);
    CHECK(limited.body.find("\"m3\"") == std::string::npos);

    // No query (and a non-numeric limit) fall back to the default limit.
    const HttpResponse all =
        fixture.server.handle(make_request("GET", "/api/metrics"));
    CHECK_EQ(count_occurrences(all.body, "\"iteration\""), 5);

    const HttpResponse garbage =
        fixture.server.handle(make_request("GET", "/api/metrics", "limit=nope"));
    CHECK_EQ(count_occurrences(garbage.body, "\"iteration\""), 5);

    // limit=0 is clamped to 1, like the Python server.
    const HttpResponse zero =
        fixture.server.handle(make_request("GET", "/api/metrics", "limit=0"));
    CHECK_EQ(count_occurrences(zero.body, "\"iteration\""), 1);
    CHECK(zero.body.find("\"m5\"") != std::string::npos);

    // Other query parameters are ignored.
    const HttpResponse other =
        fixture.server.handle(make_request("GET", "/api/metrics", "foo=1&limit=3"));
    CHECK_EQ(count_occurrences(other.body, "\"iteration\""), 3);
}

void api_control_get_and_post()
{
    Fixture fixture;

    const HttpResponse initial =
        fixture.server.handle(make_request("GET", "/api/control"));
    CHECK_EQ(initial.status, 200);
    JsonObject parsed;
    CHECK(parse_object(initial.body, parsed));
    CHECK(parsed.empty());

    const HttpResponse pause = fixture.server.handle(
        make_request("POST", "/api/control", "", "{\"action\": \"pause\"}"));
    CHECK_EQ(pause.status, 200);
    JsonObject control;
    CHECK(parse_object(pause.body, control));
    CHECK(get_bool(control, "pause"));
    CHECK(!get_bool(control, "resume"));
    CHECK(get_number(control, "requested_at") > 0.0);
    CHECK(get_bool(read_control(fixture.run.string()), "pause"));

    const HttpResponse resume = fixture.server.handle(
        make_request("POST", "/api/control", "", "{\"action\":\"resume\"}"));
    CHECK_EQ(resume.status, 200);
    JsonObject resumed;
    CHECK(parse_object(resume.body, resumed));
    CHECK(get_bool(resumed, "resume"));
    CHECK(!get_bool(resumed, "pause"));

    const HttpResponse current =
        fixture.server.handle(make_request("GET", "/api/control"));
    JsonObject current_control;
    CHECK(parse_object(current.body, current_control));
    CHECK(get_bool(current_control, "resume"));
    CHECK(!get_bool(current_control, "pause"));
}

void api_control_rejects_bad_requests()
{
    Fixture fixture;
    const std::vector<std::string> bad_bodies = {
        "",                                   // empty
        "not json",                           // garbage
        "[]",                                 // not an object
        "{}",                                 // missing action
        "{\"action\": \"restart\"}",           // unknown action
        "{\"action\": \"PAUSE\"}",             // actions are case-sensitive
        "{\"action\": 3}",                    // wrong type
        "{\"action\": {\"name\": \"pause\"}}",  // nested value
    };
    for (const std::string& body : bad_bodies) {
        const HttpResponse response =
            fixture.server.handle(make_request("POST", "/api/control", "", body));
        CHECK_EQ(response.status, 400);
        JsonObject error;
        CHECK(parse_object(response.body, error));
        CHECK(!get_string(error, "error").empty());
    }

    // None of the rejected requests wrote control.json.
    CHECK(read_control(fixture.run.string()).empty());
}

void unknown_routes_and_methods()
{
    Fixture fixture;
    write_file(fixture.dashboard / "index.html", "hi");

    const HttpResponse unknown_api =
        fixture.server.handle(make_request("GET", "/api/nope"));
    CHECK_EQ(unknown_api.status, 404);
    JsonObject error;
    CHECK(parse_object(unknown_api.body, error));
    CHECK_EQ(get_string(error, "error"), std::string("unknown endpoint /api/nope"));

    const HttpResponse unknown_post =
        fixture.server.handle(make_request("POST", "/api/nope", "", "{}"));
    CHECK_EQ(unknown_post.status, 404);

    const HttpResponse post_static =
        fixture.server.handle(make_request("POST", "/index.html", "", "{}"));
    CHECK_EQ(post_static.status, 405);

    const HttpResponse put = fixture.server.handle(make_request("PUT", "/api/control"));
    CHECK_EQ(put.status, 405);

    // A query string embedded in the path still routes correctly.
    const HttpResponse embedded =
        fixture.server.handle(make_request("GET", "/api/state?limit=1"));
    CHECK_EQ(embedded.status, 200);
}

// ---------------------------------------------------------------------------
// end-to-end socket test
// ---------------------------------------------------------------------------

bool winsock_ready()
{
    static const bool ready = [] {
        WSADATA data{};
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    return ready;
}

uint16_t find_free_port()
{
    const SOCKET probe = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (probe == INVALID_SOCKET) {
        return 0;
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    uint16_t port = 0;
    if (bind(probe, reinterpret_cast<sockaddr*>(&address), sizeof address) == 0) {
        int length = sizeof address;
        if (getsockname(probe, reinterpret_cast<sockaddr*>(&address), &length) == 0) {
            port = ntohs(address.sin_port);
        }
    }
    closesocket(probe);
    return port;
}

SOCKET connect_local(uint16_t port)
{
    for (int attempt = 0; attempt < 200; ++attempt) {
        const SOCKET client = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (client == INVALID_SOCKET) {
            return INVALID_SOCKET;
        }
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        if (connect(client, reinterpret_cast<sockaddr*>(&address),
                    sizeof address) == 0) {
            const DWORD timeout_ms = 5000;
            setsockopt(client, SOL_SOCKET, SO_RCVTIMEO,
                       reinterpret_cast<const char*>(&timeout_ms),
                       sizeof timeout_ms);
            return client;
        }
        closesocket(client);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return INVALID_SOCKET;
}

bool send_text(SOCKET client, const std::string& text)
{
    std::size_t sent = 0;
    while (sent < text.size()) {
        const int written = send(client, text.data() + sent,
                                 static_cast<int>(text.size() - sent), 0);
        if (written == SOCKET_ERROR || written == 0) {
            return false;
        }
        sent += static_cast<std::size_t>(written);
    }
    return true;
}

std::string read_all(SOCKET client)
{
    std::string data;
    char buffer[4096];
    for (;;) {
        const int received = recv(client, buffer, static_cast<int>(sizeof buffer), 0);
        if (received <= 0) {
            break;
        }
        data.append(buffer, static_cast<std::size_t>(received));
    }
    return data;
}

void end_to_end_socket_roundtrip()
{
    CHECK(winsock_ready());
    if (!winsock_ready()) {
        return;
    }

    Fixture fixture;
    write_file(fixture.dashboard / "index.html", "head-body");
    write_file(fixture.dashboard / "app.js", "console.log(2);");
    JsonObject state;
    state["status"] = JsonValue("running");
    state["iteration"] = JsonValue(7);
    write_state(fixture.run.string(), state);

    // Bind a probed free port; retry if another process grabbed it in between.
    std::unique_ptr<HttpServer> server;
    uint16_t port = 0;
    for (int attempt = 0; attempt < 10 && !server; ++attempt) {
        port = find_free_port();
        if (port == 0) {
            break;
        }
        auto candidate = std::make_unique<HttpServer>(
            "127.0.0.1", port, fixture.dashboard.string(), fixture.run.string());
        if (candidate->start()) {
            server = std::move(candidate);
        }
    }
    CHECK(server != nullptr);
    if (!server) {
        return;
    }

    std::thread worker([&server] { server->serve(); });

    // GET /api/state
    {
        const SOCKET client = connect_local(port);
        CHECK(client != INVALID_SOCKET);
        if (client != INVALID_SOCKET) {
            CHECK(send_text(client,
                            "GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Connection: close\r\n\r\n"));
            const std::string response = read_all(client);
            closesocket(client);
            CHECK(response.rfind("HTTP/1.1 200", 0) == 0);
            CHECK(response.find("Content-Type: application/json") != std::string::npos);
            CHECK(response.find("\"status\":\"running\"") != std::string::npos);
            CHECK(response.find("\"iteration\":7") != std::string::npos);
        }
    }

    // Static file with the right content type.
    {
        const SOCKET client = connect_local(port);
        CHECK(client != INVALID_SOCKET);
        if (client != INVALID_SOCKET) {
            CHECK(send_text(client, "GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"));
            const std::string response = read_all(client);
            closesocket(client);
            CHECK(response.rfind("HTTP/1.1 200", 0) == 0);
            CHECK(response.find("Content-Type: text/javascript") != std::string::npos);
            CHECK(response.find("console.log(2);") != std::string::npos);
        }
    }

    // POST /api/control with a Content-Length body.
    {
        const SOCKET client = connect_local(port);
        CHECK(client != INVALID_SOCKET);
        if (client != INVALID_SOCKET) {
            const std::string body = "{\"action\": \"save\"}";
            CHECK(send_text(client,
                            "POST /api/control HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body));
            const std::string response = read_all(client);
            closesocket(client);
            CHECK(response.rfind("HTTP/1.1 200", 0) == 0);
            CHECK(response.find("\"save\":true") != std::string::npos);
            CHECK(get_bool(read_control(fixture.run.string()), "save"));
        }
    }

    // HEAD: same headers, no body.
    {
        const SOCKET client = connect_local(port);
        CHECK(client != INVALID_SOCKET);
        if (client != INVALID_SOCKET) {
            CHECK(send_text(client, "HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"));
            const std::string response = read_all(client);
            closesocket(client);
            CHECK(response.rfind("HTTP/1.1 200", 0) == 0);
            CHECK(response.find("Content-Length: 9") != std::string::npos);
            const std::size_t header_end = response.find("\r\n\r\n");
            CHECK(header_end != std::string::npos);
            CHECK_EQ(response.size(), header_end + 4);  // no body after headers
        }
    }

    // Malformed request line: a 400, never a crash.
    {
        const SOCKET client = connect_local(port);
        CHECK(client != INVALID_SOCKET);
        if (client != INVALID_SOCKET) {
            CHECK(send_text(client, "GARBAGE\r\n\r\n"));
            const std::string response = read_all(client);
            closesocket(client);
            CHECK(response.rfind("HTTP/1.1 400", 0) == 0);
        }
    }

    server->stop();
    worker.join();
    CHECK(true);  // serve() returned after stop()
}

}  // namespace

RUN_TEST(url_decode_and_content_types)
RUN_TEST(static_files_and_content_types)
RUN_TEST(missing_files_and_traversal_are_404)
RUN_TEST(api_state_merges_state_over_latest_metric)
RUN_TEST(api_metrics_limit)
RUN_TEST(api_control_get_and_post)
RUN_TEST(api_control_rejects_bad_requests)
RUN_TEST(unknown_routes_and_methods)
RUN_TEST(end_to_end_socket_roundtrip)
