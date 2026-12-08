// Embedded single-page Private Chat web UI served at GET /.
//
// Contract: specs/SLICE-4-PRIVATE-SURFACE.md §4.
//  * 100% self-contained inline HTML/CSS/JS: no external URLs of any kind
//    (no "://" anywhere, no <script src>, no CDN, no telemetry), so it runs
//    under the server's strict CSP (default-src 'none').
//  * Model output is only ever inserted through textContent (never
//    innerHTML / outerHTML / insertAdjacentHTML / document.write).
//
// Pure C++20 (no Metal / Objective-C).
#pragma once

#include <string_view>

namespace q4m {

std::string_view private_chat_html();

}  // namespace q4m
