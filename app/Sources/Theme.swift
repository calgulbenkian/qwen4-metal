import SwiftUI

extension AppAppearanceTheme {
    var scheme: ColorScheme { self == .cedarDark ? .dark : .light }
    var paper: Color {
        switch self {
        case .snowCountry: return Color(red: 0.976, green: 0.977, blue: 0.967)
        case .cedarDark: return Color(red: 0.102, green: 0.13, blue: 0.126)
        case .tottoriSlate: return Color(red: 0.917, green: 0.934, blue: 0.95)
        }
    }
    var ink: Color {
        switch self {
        case .snowCountry: return Color(red: 0.11, green: 0.34, blue: 0.27)
        case .cedarDark: return Color(red: 0.68, green: 0.87, blue: 0.76)
        case .tottoriSlate: return Color(red: 0.12, green: 0.29, blue: 0.44)
        }
    }
    var warningInk: Color {
        switch self {
        case .snowCountry, .tottoriSlate: return Color(red: 0.56, green: 0.18, blue: 0.03)
        case .cedarDark: return Color(red: 0.98, green: 0.78, blue: 0.48)
        }
    }
    var warningFill: Color {
        switch self {
        case .snowCountry, .tottoriSlate: return Color(red: 0.96, green: 0.90, blue: 0.84)
        case .cedarDark: return Color(red: 0.24, green: 0.16, blue: 0.10)
        }
    }
}

extension Font {
    static let code = Font.system(size: 12, design: .monospaced)
    static let workbench = Font.system(size: 13)
}

struct SourcePane: View {
    let text: String

    var body: some View {
        ScrollView([.vertical, .horizontal]) {
            Text(verbatim: text).font(.code).fixedSize().textSelection(.enabled).padding(12)
        }
        .frame(maxWidth: .infinity, minHeight: 180, idealHeight: 310, maxHeight: 440, alignment: .topLeading)
        .background(.background, in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
    }
}
