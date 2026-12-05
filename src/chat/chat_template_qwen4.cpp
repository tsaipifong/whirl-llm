// Qwen4 chat template (see include/whirl/chat.h, TemplateKind::qwen4): hand-coded from the Qwen4-35B-A3B GGUF's
// tokenizer.chat_template (11670 bytes; differs from llama.cpp b12969 models/templates/Qwen4-35B-A3B.jinja only in
// where the empty think block sits relative to the generation mask, same text). Compared character for character
// with that template rendered by llama.cpp b12969's Jinja engine: tests/unit/qwen4_tmpl_vectors.inc
// (tests/qwen4_text/gen_tmpl_vectors.py). Deliberate differences: chat.h.
// SPDX-License-Identifier: Apache-2.0

#include "whirl/chat.h"
#include "whirl/json_fields.h"  // trimWs, getField / getStr

#include <algorithm>
#include <string_view>
#include <vector>

namespace whirl::chat::detail {

namespace {

[[noreturn]] void bad(const std::string& msg) { throw RequestError(msg); }

constexpr std::string_view k_video_placeholder = "<|vision_start|><|video_pad|><|vision_end|>";

constexpr std::string_view k_tools_head =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
    "signatures within <tools></tools> XML tags:\n<tools>\n";
constexpr std::string_view k_tools_tail =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
    "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

// `{{ x }}` / `~` / `| string` of a scalar as Jinja writes it (Python str()); containers as tojson.
void writeStr(std::string& w, const json::Value& v) {
    if (v.isString()) {
        w += v.asString();
    } else if (v.isBool()) {
        w += v.asBool() ? "True" : "False";
    } else if (v.isNull()) {
        w += "None";
    } else {
        json::dumpPython(w, v);
    }
}

std::string strOf(const json::Value& v) {
    std::string s;
    writeStr(s, v);
    return s;
}

// Jinja truthiness of a JSON value
bool truthy(const json::Value& v) {
    switch (v.kind()) {
        case json::Value::Kind::null: return false;
        case json::Value::Kind::boolean: return v.asBool();
        case json::Value::Kind::integer: return v.asInt() != 0;
        case json::Value::Kind::number: return v.asDouble() != 0.0;
        case json::Value::Kind::string: return !v.asString().empty();
        case json::Value::Kind::array: return !v.asArray().empty();
        case json::Value::Kind::object: return !v.asObject().empty();
        default: return true;
    }
}

const std::string* roleOf(const json::Value& m) {
    if (!m.isObject()) bad("each message must be an object");
    return getStr(m, "role");
}

// render_content(content)
std::string renderContent(const json::Value* v, const ChatOptions& opt) {
    if (!v || v->isNull()) return {};
    if (v->isString()) return v->asString();
    if (!v->isArray()) return json::dumpPython(*v);  // `content | tojson`
    std::string out;
    for (const json::Value& it : v->asArray()) {
        if (it.isString()) {
            out += it.asString();
            continue;
        }
        if (!it.isObject()) bad("content parts must be objects or strings");
        const std::string* type = getStr(it, "type");
        const std::string_view t = type ? std::string_view(*type) : std::string_view{};
        if (t == "text") {
            if (const json::Value* tx = getField(it, "text"); tx && truthy(*tx)) writeStr(out, *tx);
        } else if (t == "image" || t == "image_url" || t == "video" || t == "video_url") {
            // WHIRL: media only with an image encoder loaded (the server checks the parts first, as for every kind)
            if (!opt.allow_media) bad("image / video content is not supported by this server");
            out += (t == "image" || t == "image_url") ? k_image_placeholder : k_video_placeholder;
        } else if (t == "audio" || t == "audio_url") {
            bad("audio content is not supported by this server");
        } else {
            bad("Unexpected content part type " + std::string(type ? *type : "None") +
                ". Supported types are text, image, image_url, video, video_url, audio and audio_url.");
        }
    }
    return out;
}

// render_reasoning(reasoning)
std::string renderReasoning(const json::Value& v) {
    if (v.isNull()) return {};
    if (v.isString()) return v.asString();
    if (!v.isArray()) return json::dumpPython(v);
    std::string out;
    for (const json::Value& it : v.asArray()) {
        if (it.isString()) {
            out += it.asString();
            continue;
        }
        if (!it.isObject()) bad("reasoning parts must be objects or strings");
        const json::Value* type = getField(it, "type");
        if (!type || type->isNull() || (type->isString() && type->asString() == "text")) {
            if (const json::Value* tx = getField(it, "text"); tx && truthy(*tx)) writeStr(out, *tx);
        } else {
            json::dumpPython(out, it);
        }
    }
    return out;
}

// render_tools(tools)
void renderTools(std::string& w, const json::Array& tools) {
    w += k_tools_head;
    for (const json::Value& tool : tools) {
        if (!tool.isObject()) bad("Unexpected tool spec. Expected a function schema dict.");
        const json::Value* fn = tool.get("function");  // `'function' in tool`: a null value counts
        const std::string* type = getStr(tool, "type");
        if (type && *type == "function" && fn) {
            json::dumpPython(w, tool);
        } else {
            json::Object o;
            o.set("type", json::Value("function"));
            o.set("function", fn ? *fn : tool);
            json::dumpPython(w, json::Value(std::move(o)));
        }
        w.push_back('\n');
    }
    w += k_tools_tail;
}

// render_tool_calls(tool_calls)
void renderToolCalls(std::string& w, const json::Value& tcv) {
    if (!tcv.isArray()) bad("assistant.tool_calls must be an array");
    for (const json::Value& tc : tcv.asArray()) {
        if (!tc.isObject()) bad("tool_calls entries must be objects");
        const json::Value* fn = getField(tc, "function");
        const json::Value& src = fn && fn->isObject() ? *fn : tc;
        const json::Value* name = src.get("name");  // .get('name', ''): a null name is written as None
        const json::Value* args = getField(src, "arguments");
        w += "<tool_call>\n<function=";
        if (name) writeStr(w, *name);
        w += ">\n";
        // WHIRL: a JSON string is parsed into an object (the template raises for a non-blank string)
        json::Value parsed;
        if (args && args->isString()) {
            if (trimWs(args->asString()).empty()) {
                args = nullptr;
            } else {
                try {
                    parsed = json::parse(args->asString());
                } catch (const json::ParseError&) {
                    bad("tool_call.function.arguments is not valid JSON");
                }
                if (!parsed.isObject()) bad("tool_call.function.arguments must be a JSON object");
                args = &parsed;
            }
        }
        if (args && args->isObject()) {
            for (const json::Member& kv : args->asObject().members()) {
                w += "<parameter=";
                w += kv.first;
                w += ">\n";
                if (kv.second.isString())
                    w += kv.second.asString();
                else
                    json::dumpPython(w, kv.second);
                w += "\n</parameter>\n";
            }
        } else if (args && !args->isNull()) {
            bad("Unexpected argument types. Expected dict.");
        }
        w += "</function>\n</tool_call>";
    }
}

// The template's tool-result ordering: a run of tool messages is sorted by the position of its tool_call_id in the
// preceding assistant's tool_calls when every result resolves and is text only; otherwise the run keeps its order.
std::vector<const json::Value*> orderMessages(const json::Array& msgs) {
    std::vector<const json::Value*> out;
    std::vector<std::string> call_ids;
    struct Pending {
        std::size_t position;
        const json::Value* message;
    };
    std::vector<Pending> pending;
    bool unresolved = false;
    auto flush = [&] {
        if (!unresolved)
            std::stable_sort(pending.begin(), pending.end(),
                             [](const Pending& x, const Pending& y) { return x.position < y.position; });
        for (const Pending& p : pending) out.push_back(p.message);
        pending.clear();
        unresolved = false;
    };
    for (const json::Value& m : msgs) {
        const std::string* role = roleOf(m);
        if (!role || *role != "tool") {
            flush();
            if (role && *role == "assistant") {
                call_ids.clear();
                if (const json::Value* tcv = getField(m, "tool_calls"); tcv && tcv->isArray())
                    for (const json::Value& call : tcv->asArray())
                        if (call.isObject())
                            if (const json::Value* id = getField(call, "id"); id && !id->isNull()) call_ids.push_back(strOf(*id));
            }
            out.push_back(&m);
            continue;
        }
        if (const json::Value* c = getField(m, "content")) {
            if (c->isArray()) {
                for (const json::Value& part : c->asArray()) {
                    if (part.isString()) continue;
                    const std::string* t = part.isObject() ? getStr(part, "type") : nullptr;
                    if (!t || *t != "text") unresolved = true;
                }
            } else if (!c->isNull() && !c->isString()) {
                unresolved = true;
            }
        }
        std::size_t position = 0;
        bool found = false;
        if (const json::Value* cid = getField(m, "tool_call_id"); cid && !cid->isNull()) {
            const std::string s = strOf(*cid);
            for (std::size_t k = 0; k < call_ids.size() && !found; ++k)
                if (call_ids[k] == s) position = k, found = true;
        }
        if (!found) unresolved = true;
        pending.push_back({position, &m});
    }
    flush();
    return out;
}

}  // namespace

std::string renderChatQwen4(const json::Array& msgs, const json::Array& tools, const ChatOptions& opt) {
    std::string effort = "off";
    if (opt.think) {
        effort = "high";
        if (opt.effort) {
            const std::optional<std::string> c = canonicalEffortQwen4(*opt.effort);
            if (!c) bad("unexpected reasoning_effort (supported: xhigh / max / ultra, high / medium, low / minimal, off / none)");
            if (*c == "off") bad("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
            effort = *c;
        }
    }
    const bool preserve = opt.preserve_thinking.value_or(true);

    std::string w = "<|im_start|>system\nReasoning effort is set to ";
    w += effort;
    w += '.';
    if (!tools.empty()) {
        w += "\n\n";
        renderTools(w, tools);
    }
    w += "<|im_end|>\n";

    const std::vector<const json::Value*> order = orderMessages(msgs);
    std::size_t last_user = 0;
    bool any_user = false;
    if (!preserve)
        for (std::size_t i = 0; i < order.size(); ++i)
            if (const std::string* r = roleOf(*order[i]); r && *r == "user") last_user = i, any_user = true;

    for (std::size_t i = 0; i < order.size(); ++i) {
        const json::Value& m = *order[i];
        const std::string* r = roleOf(m);
        const std::string_view role = !r ? std::string_view{} : *r == "developer" ? std::string_view("system") : std::string_view(*r);
        if (role == "system" || role == "user") {
            w += "<|im_start|>";
            w += role;
            w.push_back('\n');
            w += renderContent(getField(m, "content"), opt);
            w += "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (!preserve && any_user && i < last_user) {
                // with preserve_thinking=false, reasoning survives only on and after the last user turn
            } else if (const json::Value* rc = m.get("reasoning_content")) {  // `in message`: a null value counts
                reasoning = std::string(trimWs(renderReasoning(*rc)));
            } else if (const json::Value* rs = m.get("reasoning")) {
                reasoning = std::string(trimWs(renderReasoning(*rs)));
            }
            const std::string content(trimWs(renderContent(getField(m, "content"), opt)));
            // effort off without reasoning writes the same "<think></think>" text (only the training mask differs)
            w += "<|im_start|>assistant\n<think>";
            w += reasoning;
            w += "</think>";
            w += content;
            if (const json::Value* tcv = getField(m, "tool_calls"); tcv && truthy(*tcv)) renderToolCalls(w, *tcv);
            w += "<|im_end|>\n";
        } else if (role == "tool") {
            w += "<|im_start|>tool\n";
            w += renderContent(getField(m, "content"), opt);
            w += "\n<|im_end|>\n";
        } else {
            bad("Unexpected message role " + (r ? *r : std::string("None")) +
                ". Supported roles are system, developer, user, assistant and tool.");
        }
    }
    w += "<|im_start|>assistant\n<think>";
    if (effort == "off") w += "</think>";
    return w;
}

}  // namespace whirl::chat::detail
