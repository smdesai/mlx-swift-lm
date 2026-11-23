// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLX

private let gemma4GrammarLogger = MLXLogger(label: "SchemaConverter")

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension SchemaConverter {

    /// Gemma 4's string delimiter, a token of its own (`ToolCallFormat.gemma4`).
    static let gemma4Quote = "<|\"|>"

    /// The required-mode grammar for a model whose template writes Gemma 4's calls,
    /// `<|tool_call>call:NAME{key:value,…}<tool_call|>`, as a structural tag: one tag per tool,
    /// its arguments held to the tool's schema in Gemma's own value syntax (``Gemma4ArgumentGrammar``).
    ///
    /// The same rules as ``encodeXMLFunctionToolCallingGrammar(tools:allowsText:)``: at most one
    /// call, and with `allowsText` the model may reply in text instead (after a tool result); without
    /// it, the output must be a call.
    static func encodeGemma4ToolCallingGrammar(
        tools: [Transcript.ToolDefinition],
        allowsText: Bool
    ) throws -> String {
        guard !tools.isEmpty else {
            throw SchemaConversionError.noTools
        }

        let encoder = JSONEncoder()
        let toolTags: [[String: Any]] = try tools.map { tool in
            let paramsData = try encoder.encode(tool.parameters)
            let paramsAny = try JSONSerialization.jsonObject(with: paramsData)
            // Lists keep their item bound; the strings in them aren't bounded, which would cost
            // seconds to compile against Gemma's vocabulary (`boundingLists`). A string ends at
            // `<|"|>`, its own token, and the generation's token budget still bounds it.
            let schema = boundingLists(paramsAny, boundsStrings: false) as? [String: Any] ?? [:]
            return [
                "type": "tag",
                "begin": "<|tool_call>call:\(tool.name)",
                "content": [
                    "type": "grammar",
                    "grammar": Gemma4ArgumentGrammar.ebnf(forArguments: schema),
                ],
                "end": "<tool_call|>",
            ]
        }
        let structuralTag: [String: Any] = [
            "type": "structural_tag",
            "format": [
                "type": "triggered_tags",
                "triggers": ["<|tool_call>"],
                "tags": toolTags,
                "at_least_one": !allowsText,
                "stop_after_first": true,
            ] as [String: Any],
        ]

        let jsonString = try orderedJSONString(structuralTag)
        gemma4GrammarLogger.debug(
            "Gemma 4 tool-calling structural-tag JSON (\(jsonString.utf8.count) bytes, "
                + "\(tools.count) tools, text \(allowsText ? "allowed" : "not allowed"))"
        )
        return jsonString
    }
}

/// xgrammar EBNF for a tool's arguments in Gemma 4's call syntax, from the tool's JSON schema.
///
/// Gemma writes an object as `{key:value,…}` with bare keys, a string as `<|"|>text<|"|>`, and
/// numbers, booleans and `null` bare; arrays are `[value,…]`. No whitespace. Keys come in
/// alphabetical order, the order its chat template declares them in and replays earlier calls in.
/// Required keys must appear; optional ones may. `GemmaFunctionParser` reads the result.
///
/// Covered: `type` (one or several), `properties`/`required`, `items` with `minItems`/`maxItems`,
/// `maxLength`, `enum`, `const`, `anyOf`/`oneOf`, and `$ref` into `$defs` (recursion included).
/// Anything else becomes any value in the syntax.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
struct Gemma4ArgumentGrammar {
    private let defs: [String: Any]
    private var rules: [String] = []
    private var defRules: [String: String] = [:]
    private var ruleCount = 0

    private init(defs: [String: Any]) {
        self.defs = defs
    }

    /// The grammar for `schema`, an object schema: its root rule is the whole `{…}`.
    static func ebnf(forArguments schema: [String: Any]) -> String {
        var builder = Gemma4ArgumentGrammar(defs: schema["$defs"] as? [String: Any] ?? [:])
        let root = builder.object(schema)
        return (["root ::= \(root)"] + builder.rules + commonRules).joined(separator: "\n")
    }

    private static let quote = literal(SchemaConverter.gemma4Quote)

    /// The rules every grammar shares. A string's text may hold any character but can't contain
    /// `<|`, so its closing delimiter is never ambiguous.
    private static let commonRules = [
        "gemma_str_char ::= [^<] | \"<\" [^|]",
        "gemma_str ::= \(quote) gemma_str_char* \(quote)",
        "gemma_int ::= \"-\"? [0-9]+",
        "gemma_num ::= \"-\"? [0-9]+ (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?",
        "gemma_bool ::= \"true\" | \"false\"",
        "gemma_key ::= [a-zA-Z_] [a-zA-Z0-9_]*",
        "gemma_any ::= gemma_str | gemma_num | gemma_bool | \"null\""
            + " | \"[\" (gemma_any (\",\" gemma_any)*)? \"]\""
            + " | \"{\" (gemma_key \":\" gemma_any (\",\" gemma_key \":\" gemma_any)*)? \"}\"",
    ]

    /// An EBNF string literal.
    private static func literal(_ text: String) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default: out.unicodeScalars.append(scalar)
            }
        }
        return out + "\""
    }

    /// Adds a rule with `body` and returns its name.
    private mutating func rule(_ body: String) -> String {
        ruleCount += 1
        let name = "gemma_r\(ruleCount)"
        rules.append("\(name) ::= \(body)")
        return name
    }

    /// The expression for one value of `schema`.
    private mutating func value(_ schema: Any) -> String {
        guard let schema = schema as? [String: Any] else { return "gemma_any" }

        if let ref = schema["$ref"] as? String {
            let name = String(ref.split(separator: "/").last ?? "")
            if let existing = defRules[name] { return existing }
            guard let definition = defs[name] else { return "gemma_any" }
            ruleCount += 1
            let ruleName = "gemma_def\(ruleCount)"
            defRules[name] = ruleName  // before the body, so a recursive type refers to itself
            let body = value(definition)
            rules.append("\(ruleName) ::= \(body)")
            return ruleName
        }
        if let alternatives = (schema["anyOf"] ?? schema["oneOf"]) as? [Any], !alternatives.isEmpty
        {
            return "(" + alternatives.map { value($0) }.joined(separator: " | ") + ")"
        }
        if let options = schema["enum"] as? [Any], !options.isEmpty {
            return "(" + options.map(Self.constant).joined(separator: " | ") + ")"
        }
        if let constant = schema["const"] {
            return Self.constant(constant)
        }
        if let types = schema["type"] as? [String] {
            return "("
                + types.map { type in
                    var single = schema
                    single["type"] = type
                    return value(single)
                }.joined(separator: " | ") + ")"
        }

        switch schema["type"] as? String {
        case "string":
            if let maxLength = schema["maxLength"] as? Int {
                return "\(Self.quote) gemma_str_char{0,\(maxLength)} \(Self.quote)"
            }
            return "gemma_str"
        case "integer": return "gemma_int"
        case "number": return "gemma_num"
        case "boolean": return "gemma_bool"
        case "null": return "\"null\""
        case "array": return array(schema)
        case "object": return object(schema)
        default:
            return schema["properties"] != nil ? object(schema) : "gemma_any"
        }
    }

    /// A constant in Gemma's syntax: a string delimited, anything else as written.
    private static func constant(_ value: Any) -> String {
        if let string = value as? String {
            return literal(SchemaConverter.gemma4Quote + string + SchemaConverter.gemma4Quote)
        }
        if let number = value as? NSNumber {
            // A JSON boolean decodes as an NSNumber too.
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                return literal(number.boolValue ? "true" : "false")
            }
            return literal(number.stringValue)
        }
        return value is NSNull ? "\"null\"" : "gemma_any"
    }

    private mutating func array(_ schema: [String: Any]) -> String {
        let item = rule(schema["items"].map { value($0) } ?? "gemma_any")
        let minimum = max(schema["minItems"] as? Int ?? 0, 0)
        let maximum = schema["maxItems"] as? Int
        if let maximum, maximum <= 0 { return "\"[\" \"]\"" }
        if let maximum, maximum == 1 {
            return minimum == 0 ? "\"[\" \(item)? \"]\"" : "\"[\" \(item) \"]\""
        }
        let more: String
        switch (minimum, maximum) {
        case (0, let maximum?): more = "(\",\" \(item)){0,\(maximum - 1)}"
        case (let minimum, let maximum?):
            more = "(\",\" \(item)){\(minimum - 1),\(max(maximum, minimum) - 1)}"
        case (0, nil): more = "(\",\" \(item))*"
        case (let minimum, nil): more = "(\",\" \(item)){\(minimum - 1),}"
        }
        let items = "\(item) \(more)"
        return minimum == 0 ? "\"[\" (\(items))? \"]\"" : "\"[\" \(items) \"]\""
    }

    /// `{key:value,…}`: the keys in alphabetical order, each required one present, each optional
    /// one present or not, with a comma between each pair. Two chains of rules carry the commas:
    /// `first` for the keys from `i` on before any has been written, `next` once one has.
    private mutating func object(_ schema: [String: Any]) -> String {
        let properties = schema["properties"] as? [String: Any] ?? [:]
        let required = Set(schema["required"] as? [String] ?? [])
        let keys = properties.keys.sorted()
        guard !keys.isEmpty else { return "\"{\" \"}\"" }

        var first = "\"\""
        var next = "\"\""
        for key in keys.reversed() {
            let pair = "\(Self.literal(key + ":")) \(value(properties[key] ?? [String: Any]()))"
            let restFirst = first
            let restNext = next
            if required.contains(key) {
                first = rule("\(pair) \(restNext)")
                next = rule("\",\" \(pair) \(restNext)")
            } else {
                first = rule("\(pair) \(restNext) | \(restFirst)")
                next = rule("\",\" \(pair) \(restNext) | \(restNext)")
            }
        }
        return "\"{\" \(first) \"}\""
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels)
