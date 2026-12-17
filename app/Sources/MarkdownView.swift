import SwiftUI

enum MarkdownBlock: Equatable {
    case heading(Int, AttributedString)
    case paragraph(AttributedString)
    case item(String, AttributedString)
    case quote(AttributedString)
    case code(String, String)
    case table([[AttributedString]])
}

enum MarkdownParser {
    static func inline(_ source: String) -> AttributedString {
        (try? AttributedString(markdown: source, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
            ?? AttributedString(source)
    }

    private static func cells(_ line: String) -> [String]? {
        guard line.contains("|") else { return nil }
        var row = line[...]
        if row.first == "|" { row = row.dropFirst() }
        if row.last == "|" { row = row.dropLast() }
        return row.split(separator: "|", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
    }

    static func parse(_ text: String) -> [MarkdownBlock] {
        let lines = text.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")
        var blocks = [MarkdownBlock]()
        var paragraph = [String]()
        func flush() {
            if !paragraph.isEmpty {
                blocks.append(.paragraph(inline(paragraph.joined(separator: "\n"))))
                paragraph.removeAll()
            }
        }
        var i = 0
        while i < lines.count {
            let line = lines[i].trimmingCharacters(in: .whitespaces)
            i += 1
            let level = line.prefix { $0 == "#" }.count
            let number = line.prefix { $0.isNumber }
            if line.isEmpty {
                flush()
            } else if line.hasPrefix("```") {
                flush()
                let start = i
                while i < lines.count && lines[i].trimmingCharacters(in: .whitespaces) != "```" { i += 1 }
                let language = line.dropFirst(3).trimmingCharacters(in: .whitespaces)
                blocks.append(.code(language, lines[start..<i].joined(separator: "\n")))
                i += 1
            } else if (1...4).contains(level), line.dropFirst(level).first == " " {
                flush()
                blocks.append(.heading(level, inline(String(line.dropFirst(level + 1)))))
            } else if line.hasPrefix(">") {
                flush()
                blocks.append(.quote(inline(line.dropFirst().trimmingCharacters(in: .whitespaces))))
            } else if line.hasPrefix("- ") || line.hasPrefix("* ") {
                flush()
                blocks.append(.item("•", inline(String(line.dropFirst(2)))))
            } else if !number.isEmpty, line.dropFirst(number.count).hasPrefix(". ") {
                flush()
                blocks.append(.item(String(number) + ".", inline(String(line.dropFirst(number.count + 2)))))
            } else if i < lines.count, let header = cells(line),
                      let separator = cells(lines[i].trimmingCharacters(in: .whitespaces)),
                      separator.count == header.count, separator.allSatisfy({
                          $0.range(of: #"^:?-{3,}:?$"#, options: .regularExpression) != nil
                      }) {
                flush()
                i += 1
                var rows = [header.map(inline)]
                while i < lines.count, let row = cells(lines[i].trimmingCharacters(in: .whitespaces)),
                      row.count == header.count {
                    rows.append(row.map(inline))
                    i += 1
                }
                blocks.append(.table(rows))
            } else {
                paragraph.append(lines[i - 1])
            }
        }
        flush()
        return blocks
    }
}

struct CopyTextButton: View {
    let text: String
    var compact = false

    var body: some View {
        Button {
            let board = NSPasteboard.general
            let item = NSPasteboardItem()
            item.setString(text, forType: .string)
            item.setData(Data(), forType: .init("org.nspasteboard.TransientType"))
            board.clearContents()
            board.writeObjects([item])
        } label: {
            if compact { Image(systemName: "doc.on.doc") }
            else { Label("Copy", systemImage: "doc.on.doc") }
        }
        .buttonStyle(.plain)
        .foregroundStyle(GenkanPalette.seiji)
        .help(compact ? "Copy reply" : "Copy code")
        .accessibilityLabel(compact ? "Copy reply" : "Copy code")
        .disabled(text.isEmpty)
    }
}

struct MarkdownView: View {
    let text: String
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            ForEach(Array(MarkdownParser.parse(text).enumerated()), id: \.offset) { index, block in
                switch block {
                case .heading(let level, let title):
                    Text(title).font(.system(size: CGFloat(23 - level * 2), weight: .semibold))
                        .padding(.top, index == 0 ? 0 : 5)
                case .paragraph(let body): Text(body).lineSpacing(3)
                case .quote(let body):
                    Text(body).foregroundStyle(GenkanPalette.nezumi).padding(.leading, 12)
                        .overlay(alignment: .leading) { Capsule().fill(GenkanPalette.seiji).frame(width: 3) }
                case .item(let marker, let body):
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(marker).foregroundStyle(GenkanPalette.seiji).monospacedDigit()
                        Text(body)
                    }.padding(.leading, 6)
                case .code(let language, let source):
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text(verbatim: language.isEmpty ? "Code" : language)
                                .font(.gkCode.weight(.semibold)).foregroundStyle(GenkanPalette.nezumi)
                            Spacer()
                            CopyTextButton(text: source).font(.gkControl)
                        }
                        ScrollView(.horizontal) { Text(verbatim: source).font(.gkCode).fixedSize() }
                    }
                    .padding(12)
                    .background(scheme == .dark ? GenkanPalette.segTrack : GenkanPalette.washi,
                                in: RoundedRectangle(cornerRadius: 9))
                case .table(let rows):
                    ScrollView(.horizontal) {
                        Grid(alignment: .leading, horizontalSpacing: 1, verticalSpacing: 1) {
                            ForEach(rows.indices, id: \.self) { r in
                                GridRow {
                                    ForEach(rows[r].indices, id: \.self) { c in
                                        Text(rows[r][c]).font(r == 0 ? .gkControl.weight(.semibold) : .gkBody)
                                            .padding(.horizontal, 14).padding(.vertical, 6)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .background(r == 0 ? GenkanPalette.shoji : GenkanPalette.shiro, in: Rectangle())
                                    }
                                }
                            }
                        }
                        .fixedSize().padding(1).background(GenkanPalette.kumiko)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(GenkanPalette.kumiko))
                    }
                }
            }
        }
        .font(.system(size: 14))
        .foregroundStyle(GenkanPalette.sumi)
        .textSelection(.enabled)
        .fixedSize(horizontal: false, vertical: true)
        // Generated Markdown must never launch applications or open external URLs.
        .environment(\.openURL, OpenURLAction { _ in .discarded })
    }
}
