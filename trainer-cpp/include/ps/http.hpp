#pragma once

// Minimal HTTP/1.1 server for the dashboard: static files plus
// /api/state, /api/metrics and /api/control. Winsock2 is used only in
// http.cpp - this header stays free of Windows headers.

#include <atomic>
#include <cstdint>
#include <string>

namespace ps {

struct HttpRequest {
    std::string method;  // "GET", "POST", "HEAD"
    std::string path;    // decoded path without the query string
    std::string query;   // raw query string, e.g. "limit=100"
    std::string body;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "text/plain; charset=utf-8";
    std::string body;
};

class HttpServer {
public:
    // `static_dir` is served for non-/api paths (usually trainer/dashboard/),
    // `run_dir` holds state.json / metrics.jsonl / control.json.
    HttpServer(std::string host, uint16_t port, std::string static_dir, std::string run_dir);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    bool start();  // create the socket, bind and listen; false on error
    void serve();  // blocking accept loop until stop()
    void stop();   // close the socket and make serve() return

    // Routes one request without any socket involved (unit-testable).
    HttpResponse handle(const HttpRequest& request) const;

private:
    std::string host_;
    uint16_t port_ = 0;
    std::string static_dir_;
    std::string run_dir_;
    std::atomic<bool> running_{false};
    intptr_t listen_socket_ = -1;  // Winsock SOCKET; -1 = closed
};

// Percent-decoding for request paths ("%20" -> ' ', '+' -> ' ').
std::string url_decode(const std::string& text);
// MIME type for a file name ("index.html" -> "text/html; charset=utf-8").
std::string content_type_for(const std::string& path);

}  // namespace ps
