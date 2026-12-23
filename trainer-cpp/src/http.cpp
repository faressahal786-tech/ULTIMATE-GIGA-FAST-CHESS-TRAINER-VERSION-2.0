// Dashboard HTTP server: static files from trainer/dashboard/ plus the JSON
// API (/api/state, /api/metrics, /api/control) over Winsock2.
//
// Threading model: one blocking accept loop (serve()) handles one connection
// at a time - the dashboard is a handful of requests from one browser, so a
// thread pool would only add complexity. stop() is safe to call from another
// thread: it clears the running flag and closes the listening socket, which
// makes a blocking accept() return immediately. The socket handle is accessed
// through std::atomic_ref<intptr_t> so closing it concurrently with accept()
// is well-defined (the header stores it as an intptr_t to stay Windows-free).
//
// Request routing lives in HttpServer::handle(), which never touches a
// socket, so the routing logic is unit-tested directly; serve() only does the
// Winsock read/parse/write plumbing around it.

#include "ps/http.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "ps/json.hpp"
#include "ps/metrics.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace ps {
namespace {

namespace fs = std::filesystem;

// Mirrors trainer/pawnstorm_trainer/dashboard_server.py.
constexpr int kDefaultMetricsLimit = 300;
constexpr int kMaxMetricsLimit = 5000;
constexpr std::size_t kMaxHeaderBytes = 16 * 1024;
constexpr std::size_t kMaxBodyBytes = 64 * 1024;

// SOCKET is unsigned; INVALID_SOCKET cast to intptr_t is -1, which is also the
// header's "closed" sentinel.
constexpr intptr_t kInvalidSocket = static_cast<intptr_t>(INVALID_SOCKET);

// -- winsock lifetime ---------------------------------------------------------
// WSAStartup/WSACleanup are reference-counted; one process-wide guard keeps
// the library alive for as long as any HttpServer exists.
bool ensure_winsock()
{
    struct Guard {
        bool ok = false;
        Guard()
        {
            WSADATA data{};
            ok = WSAStartup(MAKEWORD(2, 2), &data) == 0;
        }
        ~Guard()
        {
            if (ok) {
                WSACleanup();
            }
        }
    };
    static Guard guard;
    return guard.ok;
}

// -- small string helpers ----------------------------------------------------
std::string to_lower(std::string text)
{
    for (char& c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

std::string trim(std::string text)
{
    const auto is_space = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && is_space(text[begin])) {
        ++begin;
    }
    while (end > begin && is_space(text[end - 1])) {
        --end;
    }
    return text.substr(begin, end - begin);
}

int hex_digit(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// HTTP methods are uppercase tokens; anything else is a malformed request.
bool method_valid(const std::string& method)
{
    if (method.empty()) {
        return false;
    }
    for (const char c : method) {
        if (c < 'A' || c > 'Z') {
            return false;
        }
    }
    return true;
}

// -- responses ---------------------------------------------------------------
const char* status_text(int status)
{
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        default: return "Unknown";
    }
}

HttpResponse text_response(int status, std::string text)
{
    HttpResponse response;
    response.status = status;
    response.content_type = "text/plain; charset=utf-8";
    if (text.empty() || text.back() != '\n') {
        text += '\n';
    }
    response.body = std::move(text);
    return response;
}

HttpResponse json_response(int status, const JsonObject& object)
{
    HttpResponse response;
    response.status = status;
    response.content_type = "application/json; charset=utf-8";
    response.body = dump_object(object);
    response.body += '\n';
    return response;
}

HttpResponse json_error(int status, const std::string& message)
{
    JsonObject object;
    object["error"] = JsonValue(message);
    return json_response(status, object);
}

// json.hpp only serializes objects, so arrays are assembled here.
HttpResponse json_array_response(int status, const std::vector<JsonObject>& objects)
{
    HttpResponse response;
    response.status = status;
    response.content_type = "application/json; charset=utf-8";
    std::string body = "[";
    for (std::size_t i = 0; i < objects.size(); ++i) {
        if (i != 0) {
            body += ',';
        }
        body += dump_object(objects[i]);
    }
    body += "]\n";
    response.body = std::move(body);
    return response;
}

// -- static files ------------------------------------------------------------
// Resolves `request_path` inside `static_dir` and serves the file. Every
// escape hatch is rejected up front (absolute paths, drive letters, "..",
// backslashes, NUL bytes) and the canonical target is checked to stay under
// the canonical base, so neither ".." nor a symlink can leave the directory.
HttpResponse serve_static(const std::string& static_dir, const std::string& request_path)
{
    std::string relative_path = request_path;
    while (!relative_path.empty() && relative_path.front() == '/') {
        relative_path.erase(relative_path.begin());
    }
    if (relative_path.empty() || relative_path.back() == '/') {
        relative_path += "index.html";
    }

    if (relative_path.find('\0') != std::string::npos ||
        relative_path.find('\\') != std::string::npos) {
        return text_response(404, "not found");
    }
    const fs::path relative(relative_path);
    if (relative.is_absolute() || relative.has_root_name() ||
        relative.has_root_directory()) {
        return text_response(404, "not found");
    }
    for (const fs::path& part : relative) {
        if (part == fs::path("..")) {
            return text_response(404, "not found");
        }
    }

    std::error_code ec;
    const fs::path base = fs::weakly_canonical(static_dir, ec);
    if (ec) {
        return text_response(404, "not found");
    }
    const fs::path target = fs::weakly_canonical(base / relative, ec);
    if (ec) {
        return text_response(404, "not found");
    }

    // Prefix check on path components: target must live under base.
    auto base_it = base.begin();
    auto target_it = target.begin();
    for (; base_it != base.end(); ++base_it, ++target_it) {
        if (target_it == target.end() || *target_it != *base_it) {
            return text_response(404, "not found");
        }
    }

    fs::path file = target;
    if (fs::is_directory(file, ec)) {
        file /= "index.html";
    }
    if (!fs::is_regular_file(file, ec)) {
        return text_response(404, "not found");
    }

    std::ifstream in(file, std::ios::binary);
    if (!in) {
        return text_response(500, "could not read dashboard file");
    }
    std::string body((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (in.bad()) {
        return text_response(500, "could not read dashboard file");
    }

    HttpResponse response;
    response.status = 200;
    response.content_type = content_type_for(file.string());
    response.body = std::move(body);
    return response;
}

// -- API helpers -------------------------------------------------------------
int parse_limit(std::string_view query)
{
    std::size_t pos = 0;
    while (pos < query.size()) {
        std::size_t amp = query.find('&', pos);
        if (amp == std::string_view::npos) {
            amp = query.size();
        }
        const std::string_view pair = query.substr(pos, amp - pos);
        const std::size_t equals = pair.find('=');
        if (equals != std::string_view::npos && pair.substr(0, equals) == "limit") {
            const std::string_view raw = pair.substr(equals + 1);
            int value = 0;
            const auto [ptr, ec] =
                std::from_chars(raw.data(), raw.data() + raw.size(), value);
            if (ec != std::errc() || ptr != raw.data() + raw.size()) {
                return kDefaultMetricsLimit;
            }
            return std::clamp(value, 1, kMaxMetricsLimit);
        }
        pos = amp + 1;
    }
    return kDefaultMetricsLimit;
}

bool is_control_action(const std::string& action)
{
    for (std::string_view candidate : CONTROL_ACTIONS) {
        if (candidate == action) {
            return true;
        }
    }
    return false;
}

HttpResponse post_control(const std::string& run_dir, const std::string& body)
{
    if (body.size() > kMaxBodyBytes) {
        return json_error(413, "request body too large");
    }
    if (body.empty()) {
        return json_error(400, "request body must be JSON");
    }
    JsonObject payload;
    if (!parse_object(body, payload)) {
        return json_error(400, "invalid JSON body");
    }
    const std::string action = get_string(payload, "action");
    if (!is_control_action(action)) {
        return json_error(400, "action must be one of: pause, resume, save, stop");
    }
    try {
        return json_response(200, write_control(run_dir, make_control(action)));
    } catch (const std::exception& error) {
        return json_error(500, error.what());
    }
}

// -- request parsing ---------------------------------------------------------
enum class ReadOutcome { Ok, Closed, BadRequest, TooLarge };

ReadOutcome read_request(SOCKET client, HttpRequest& out)
{
    std::string buffer;
    std::size_t header_end = std::string::npos;
    std::size_t delimiter = 0;
    char chunk[4096];

    // Read until the end of the header block. The limit keeps a hostile
    // client from growing the buffer without bound.
    while (header_end == std::string::npos) {
        header_end = buffer.find("\r\n\r\n");
        if (header_end != std::string::npos) {
            delimiter = 4;
            break;
        }
        header_end = buffer.find("\n\n");
        if (header_end != std::string::npos) {
            delimiter = 2;
            break;
        }
        if (buffer.size() > kMaxHeaderBytes) {
            return ReadOutcome::BadRequest;
        }
        const int received = recv(client, chunk, static_cast<int>(sizeof chunk), 0);
        if (received <= 0) {
            return buffer.empty() ? ReadOutcome::Closed : ReadOutcome::BadRequest;
        }
        buffer.append(chunk, static_cast<std::size_t>(received));
    }

    const std::string head = buffer.substr(0, header_end);
    std::string rest = buffer.substr(header_end + delimiter);

    const std::size_t line_end = head.find('\n');
    std::string request_line = head.substr(0, line_end);
    if (!request_line.empty() && request_line.back() == '\r') {
        request_line.pop_back();
    }

    std::istringstream line_stream(request_line);
    std::string method;
    std::string target;
    std::string version;
    std::string extra;
    if (!(line_stream >> method >> target >> version) || (line_stream >> extra)) {
        return ReadOutcome::BadRequest;
    }
    if (version.rfind("HTTP/", 0) != 0) {
        return ReadOutcome::BadRequest;
    }

    long long content_length = 0;
    std::size_t pos = line_end == std::string::npos ? head.size() : line_end + 1;
    while (pos < head.size()) {
        std::size_t end = head.find('\n', pos);
        if (end == std::string::npos) {
            end = head.size();
        }
        std::string line = head.substr(pos, end - pos);
        pos = end + 1;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;  // tolerate junk header lines
        }
        const std::string name = to_lower(trim(line.substr(0, colon)));
        const std::string value = trim(line.substr(colon + 1));
        if (name != "content-length") {
            continue;
        }
        if (value.empty() || value.front() == '-') {
            return ReadOutcome::BadRequest;
        }
        errno = 0;
        char* number_end = nullptr;
        const unsigned long long parsed = std::strtoull(value.c_str(), &number_end, 10);
        if (errno != 0 || number_end == value.c_str() || *number_end != '\0') {
            return ReadOutcome::BadRequest;
        }
        if (parsed > static_cast<unsigned long long>(kMaxBodyBytes)) {
            return ReadOutcome::TooLarge;
        }
        content_length = static_cast<long long>(parsed);
    }

    while (rest.size() < static_cast<std::size_t>(content_length)) {
        const int received = recv(client, chunk, static_cast<int>(sizeof chunk), 0);
        if (received <= 0) {
            return ReadOutcome::BadRequest;
        }
        rest.append(chunk, static_cast<std::size_t>(received));
    }

    // Split target into path and query, decoding the path.
    std::string path_part = target;
    std::string query_part;
    const std::size_t scheme = path_part.find("://");
    if (scheme != std::string::npos) {
        const std::size_t slash = path_part.find('/', scheme + 3);
        path_part = slash == std::string::npos ? "/" : path_part.substr(slash);
    }
    const std::size_t question = path_part.find('?');
    if (question != std::string::npos) {
        query_part = path_part.substr(question + 1);
        path_part = path_part.substr(0, question);
    }

    out.method = method_valid(method) ? method : std::string();
    out.path = url_decode(path_part);
    if (out.path.empty()) {
        out.path = "/";
    }
    out.query = query_part;
    out.body = rest.substr(0, static_cast<std::size_t>(content_length));
    if (out.method.empty()) {
        return ReadOutcome::BadRequest;
    }
    return ReadOutcome::Ok;
}

// -- connection handling -----------------------------------------------------
bool send_all(SOCKET socket, const std::string& data)
{
    std::size_t sent = 0;
    while (sent < data.size()) {
        const int written =
            send(socket, data.data() + sent, static_cast<int>(data.size() - sent), 0);
        if (written == SOCKET_ERROR || written == 0) {
            return false;
        }
        sent += static_cast<std::size_t>(written);
    }
    return true;
}

std::string serialize_response(const HttpResponse& response, bool head_only)
{
    std::ostringstream out;
    out << "HTTP/1.1 " << response.status << ' ' << status_text(response.status)
        << "\r\n";
    out << "Content-Type: " << response.content_type << "\r\n";
    out << "Content-Length: " << response.body.size() << "\r\n";
    out << "Connection: close\r\n";
    out << "Cache-Control: no-store\r\n";
    out << "X-Content-Type-Options: nosniff\r\n";
    out << "\r\n";
    if (!head_only) {
        out << response.body;
    }
    return out.str();
}

void handle_client(SOCKET client, const HttpServer& server)
{
    // Do not let a stalled client block the single-threaded loop forever.
    const DWORD timeout_ms = 5000;
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&timeout_ms), sizeof timeout_ms);

    HttpRequest request;
    const ReadOutcome outcome = read_request(client, request);
    if (outcome == ReadOutcome::Closed) {
        return;
    }

    HttpResponse response;
    bool head_only = false;
    switch (outcome) {
        case ReadOutcome::BadRequest:
            response = text_response(400, "bad request");
            break;
        case ReadOutcome::TooLarge:
            response = text_response(413, "request body too large");
            break;
        case ReadOutcome::Ok:
            head_only = request.method == "HEAD";
            try {
                response = server.handle(request);
            } catch (const std::exception&) {
                response = text_response(500, "internal server error");
            } catch (...) {
                response = text_response(500, "internal server error");
            }
            break;
        case ReadOutcome::Closed:
            return;
    }
    send_all(client, serialize_response(response, head_only));
}

}  // namespace

// -- HttpServer --------------------------------------------------------------

HttpServer::HttpServer(std::string host, uint16_t port, std::string static_dir,
                       std::string run_dir)
    : host_(std::move(host)),
      port_(port),
      static_dir_(std::move(static_dir)),
      run_dir_(std::move(run_dir))
{
}

HttpServer::~HttpServer()
{
    stop();
}

bool HttpServer::start()
{
    if (!ensure_winsock()) {
        return false;
    }
    if (std::atomic_ref<intptr_t>(listen_socket_).load() != kInvalidSocket) {
        running_.store(true);
        return true;
    }

    const SOCKET listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listener == INVALID_SOCKET) {
        return false;
    }

    const BOOL reuse = TRUE;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char*>(&reuse), sizeof reuse);

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* addresses = nullptr;
    const std::string service = std::to_string(port_);
    const char* node = host_.empty() ? nullptr : host_.c_str();
    if (getaddrinfo(node, service.c_str(), &hints, &addresses) != 0) {
        closesocket(listener);
        return false;
    }

    bool bound = false;
    for (addrinfo* address = addresses; address != nullptr;
         address = address->ai_next) {
        if (bind(listener, address->ai_addr,
                 static_cast<int>(address->ai_addrlen)) == 0) {
            bound = true;
            break;
        }
    }
    freeaddrinfo(addresses);
    if (!bound) {
        closesocket(listener);
        return false;
    }

    if (listen(listener, SOMAXCONN) != 0) {
        closesocket(listener);
        return false;
    }

    // Port 0 asks the OS for a free port; remember the one it picked.
    sockaddr_in local{};
    int local_length = sizeof local;
    if (getsockname(listener, reinterpret_cast<sockaddr*>(&local),
                    &local_length) == 0) {
        port_ = ntohs(local.sin_port);
    }

    std::atomic_ref<intptr_t>(listen_socket_)
        .store(static_cast<intptr_t>(listener));
    running_.store(true);
    return true;
}

void HttpServer::serve()
{
    if (!ensure_winsock()) {
        return;
    }
    while (running_.load()) {
        const SOCKET listener =
            static_cast<SOCKET>(std::atomic_ref<intptr_t>(listen_socket_).load());
        if (listener == INVALID_SOCKET) {
            break;
        }
        sockaddr_storage peer{};
        int peer_length = sizeof peer;
        const SOCKET client =
            accept(listener, reinterpret_cast<sockaddr*>(&peer), &peer_length);
        if (client == INVALID_SOCKET) {
            if (!running_.load()) {
                break;  // stop() closed the listening socket
            }
            continue;  // transient failure
        }
        handle_client(client, *this);
        shutdown(client, SD_SEND);
        closesocket(client);
    }
    running_.store(false);
}

void HttpServer::stop()
{
    running_.store(false);
    const intptr_t handle =
        std::atomic_ref<intptr_t>(listen_socket_).exchange(kInvalidSocket);
    if (handle != kInvalidSocket) {
        // Closing the listening socket makes a blocked accept() return.
        closesocket(static_cast<SOCKET>(handle));
    }
}

// -- routing -----------------------------------------------------------------
HttpResponse HttpServer::handle(const HttpRequest& request) const
{
    std::string path = request.path;
    std::string query = request.query;
    const std::size_t question = path.find('?');
    if (question != std::string::npos) {
        if (query.empty()) {
            query = path.substr(question + 1);
        }
        path.erase(question);
    }
    if (path.empty()) {
        path = "/";
    }

    const std::string& method = request.method;
    if (method == "GET" || method == "HEAD") {
        if (path == "/api/state") {
            // Same merge as the Python server: the latest metric line first,
            // then state.json on top (state wins on shared keys).
            JsonObject merged = latest_metric(run_dir_);
            for (const auto& [key, value] : read_state(run_dir_)) {
                merged[key] = value;
            }
            return json_response(200, merged);
        }
        if (path == "/api/metrics") {
            return json_array_response(200, read_tail(run_dir_, parse_limit(query)));
        }
        if (path == "/api/control") {
            return json_response(200, read_control(run_dir_));
        }
        if (path.rfind("/api/", 0) == 0) {
            return json_error(404, "unknown endpoint " + path);
        }
        return serve_static(static_dir_, path);
    }

    if (method == "POST") {
        if (path == "/api/control") {
            return post_control(run_dir_, request.body);
        }
        if (path.rfind("/api/", 0) == 0) {
            return json_error(404, "unknown endpoint " + path);
        }
        return text_response(405, "method not allowed");
    }
    return text_response(405, "method not allowed");
}

// -- free helpers ------------------------------------------------------------
std::string url_decode(const std::string& text)
{
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '+') {
            out += ' ';
            continue;
        }
        if (c == '%' && i + 2 < text.size()) {
            const int high = hex_digit(text[i + 1]);
            const int low = hex_digit(text[i + 2]);
            if (high >= 0 && low >= 0) {
                out += static_cast<char>(high * 16 + low);
                i += 2;
                continue;
            }
        }
        out += c;  // malformed escapes stay literal
    }
    return out;
}

std::string content_type_for(const std::string& path)
{
    std::string extension = fs::path(path).extension().string();
    extension = to_lower(extension);
    if (extension == ".html" || extension == ".htm") return "text/html; charset=utf-8";
    if (extension == ".js" || extension == ".mjs") return "text/javascript; charset=utf-8";
    if (extension == ".css") return "text/css; charset=utf-8";
    if (extension == ".json" || extension == ".map") return "application/json; charset=utf-8";
    if (extension == ".svg") return "image/svg+xml";
    if (extension == ".png") return "image/png";
    if (extension == ".jpg" || extension == ".jpeg") return "image/jpeg";
    if (extension == ".gif") return "image/gif";
    if (extension == ".ico") return "image/x-icon";
    if (extension == ".webp") return "image/webp";
    if (extension == ".woff") return "font/woff";
    if (extension == ".woff2") return "font/woff2";
    if (extension == ".ttf") return "font/ttf";
    if (extension == ".txt") return "text/plain; charset=utf-8";
    return "application/octet-stream";
}

}  // namespace ps
