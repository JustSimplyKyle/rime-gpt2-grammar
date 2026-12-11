// pk-replay: replays Project Key's test sets (tests/corpus, tests/fair) through librime with any schema.
//
//   pk-replay --shared DIR --user DIR --schema ID --format FORMAT [--keys] [--limit N] FILE.tsv... > out.jsonl
//
// Each row's bopomofo is spelled the way the schema's speller takes it (FORMAT) and set as the whole input,
// with the row's text_before as the pk_before property and pk_debug=1, so every sentence candidate's comment
// carries its Rime index, weight and model score: one JSON line per row lists the menu. tools/tune.py reads
// those lines to measure and tune the reranker offline.
//
// FORMAT  what the speller gets                                  e.g. ㄓㄨㄥˋ    schemas
//   pinyin       toneless pinyin, syllables apart with '              zhong       luna_pinyin, *_simp, …
//   terra        pinyin with terra_pinyin's tone keys - / < \ (neutral bare)  zhong\  terra_pinyin
//   bopomofo     Dachen keyboard keys, tones as keys (1st: space)    5j/4        bopomofo, bopomofo_tw
//   chasew       chasew's full internal spelling                     ZuG4        chasew
//   chasew-fuzzy chasew's short chord forms: medial dropped, form digit, neutral as 1   ZG43   chasew
//
// --compare reads hand-typed bopomofo (or, on a line without bopomofo, the schema's raw input) from stdin instead of test sets and prints, for each line, Rime's own
// sentence order beside the reranked one, the menu as shown and the time per composition with and without.
// --pace MS types each row's keys MS apart with reranking on and prints only the key count: the workload of
// tools/energy.sh.
// --plain leaves pk_debug off: the menu as a user sees it (tools/tune.py needs the debug comments).
// --keys also times each syllable as it is added (the composition after every key), with reranking off and
// on, into "keys_off_ms"/"keys_on_ms".
#include <rime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<uint32_t> Decode(const std::string& s) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < s.size();) {
    unsigned char b = static_cast<unsigned char>(s[i]);
    int n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : 4;
    uint32_t c = n == 1 ? b : b & (0x7F >> n);
    for (int k = 1; k < n && i + static_cast<size_t>(k) < s.size(); k++) c = (c << 6) | (s[i + static_cast<size_t>(k)] & 0x3F);
    out.push_back(c);
    i += static_cast<size_t>(n);
  }
  return out;
}

// One bopomofo syllable in the letters of Rime's zhuyin.yaml (pinyin_to_zhuyin): initial, medial and final
// as one letter each, then the tone digit 1–5.
std::string ZhuyinLetters(const std::string& syllable, bool* ok) {
  static const std::map<uint32_t, char> letter = {
      {U'ㄅ', 'b'}, {U'ㄆ', 'p'}, {U'ㄇ', 'm'}, {U'ㄈ', 'f'}, {U'ㄉ', 'd'}, {U'ㄊ', 't'}, {U'ㄋ', 'n'},
      {U'ㄌ', 'l'}, {U'ㄍ', 'g'}, {U'ㄎ', 'k'}, {U'ㄏ', 'h'}, {U'ㄐ', 'j'}, {U'ㄑ', 'q'}, {U'ㄒ', 'x'},
      {U'ㄓ', 'Z'}, {U'ㄔ', 'C'}, {U'ㄕ', 'S'}, {U'ㄖ', 'r'}, {U'ㄗ', 'z'}, {U'ㄘ', 'c'}, {U'ㄙ', 's'},
      {U'ㄧ', 'i'}, {U'ㄨ', 'u'}, {U'ㄩ', 'v'}, {U'ㄚ', 'a'}, {U'ㄛ', 'o'}, {U'ㄜ', 'e'}, {U'ㄝ', 'E'},
      {U'ㄞ', 'A'}, {U'ㄟ', 'I'}, {U'ㄠ', 'O'}, {U'ㄡ', 'U'}, {U'ㄢ', 'M'}, {U'ㄣ', 'N'}, {U'ㄤ', 'K'},
      {U'ㄥ', 'G'}, {U'ㄦ', 'R'},
  };
  std::string out;
  char tone = '1';
  for (uint32_t c : Decode(syllable)) {
    if (c == U'ˊ') tone = '2';
    else if (c == U'ˇ') tone = '3';
    else if (c == U'ˋ') tone = '4';
    else if (c == U'˙') tone = '5';
    else if (c == U'ˉ') tone = '1';
    else if (auto it = letter.find(c); it != letter.end()) out += it->second;
    else *ok = false;
  }
  if (out.empty()) *ok = false;
  return out + tone;
}

std::string Xlit(std::string s, const std::string& from, const std::string& to) {
  for (char& c : s) {
    if (size_t at = from.find(c); at != std::string::npos) c = to[at];
  }
  return s;
}

// Hanyu pinyin of a syllable in zhuyin letters (without its tone digit); ü as v, as luna_pinyin spells it.
std::string Pinyin(const std::string& z, bool* ok) {
  static const std::map<char, std::string> initials = {
      {'b', "b"}, {'p', "p"}, {'m', "m"}, {'f', "f"}, {'d', "d"}, {'t', "t"}, {'n', "n"}, {'l', "l"},
      {'g', "g"}, {'k', "k"}, {'h', "h"}, {'j', "j"}, {'q', "q"}, {'x', "x"}, {'Z', "zh"}, {'C', "ch"},
      {'S', "sh"}, {'r', "r"}, {'z', "z"}, {'c', "c"}, {'s', "s"}};
  // Rhyme (medial + final letters) → its spelling after an initial, and with none.
  static const std::map<std::string, std::pair<std::string, std::string>> rhymes = {
      {"", {"i", ""}},          {"a", {"a", "a"}},        {"o", {"o", "o"}},        {"e", {"e", "e"}},
      {"E", {"e", "e"}},        {"A", {"ai", "ai"}},      {"I", {"ei", "ei"}},      {"O", {"ao", "ao"}},
      {"U", {"ou", "ou"}},      {"M", {"an", "an"}},      {"N", {"en", "en"}},      {"K", {"ang", "ang"}},
      {"G", {"eng", "eng"}},    {"R", {"er", "er"}},      {"i", {"i", "yi"}},       {"ia", {"ia", "ya"}},
      {"io", {"io", "yo"}},     {"iE", {"ie", "ye"}},     {"iA", {"iai", "yai"}},   {"iO", {"iao", "yao"}},
      {"iU", {"iu", "you"}},    {"iM", {"ian", "yan"}},   {"iN", {"in", "yin"}},    {"iK", {"iang", "yang"}},
      {"iG", {"ing", "ying"}},  {"u", {"u", "wu"}},       {"ua", {"ua", "wa"}},     {"uo", {"uo", "wo"}},
      {"uA", {"uai", "wai"}},   {"uI", {"ui", "wei"}},    {"uM", {"uan", "wan"}},   {"uN", {"un", "wen"}},
      {"uK", {"uang", "wang"}}, {"uG", {"ong", "weng"}},  {"v", {"v", "yu"}},       {"vE", {"ve", "yue"}},
      {"vM", {"van", "yuan"}},  {"vN", {"vn", "yun"}},    {"vG", {"iong", "yong"}},
  };
  std::string initial, rhyme = z;
  if (!z.empty() && initials.count(z[0])) {
    initial = initials.at(z[0]);
    rhyme = z.substr(1);
  }
  auto it = rhymes.find(rhyme);
  if (it == rhymes.end() || (initial.empty() && rhyme.empty())) {
    *ok = false;
    return z;
  }
  if (initial.empty()) return it->second.second;
  std::string spelled = it->second.first;
  if (initial == "j" || initial == "q" || initial == "x") {  // ü is written u after j, q, x
    for (char& c : spelled) {
      if (c == 'v') c = 'u';
    }
  }
  return initial + spelled;
}

struct Spelling {
  std::vector<std::string> syllables;
  std::string separator;
};

Spelling Spell(const std::string& format, const std::vector<std::string>& bopomofo, bool* ok) {
  Spelling out;
  for (const std::string& s : bopomofo) {
    std::string z = ZhuyinLetters(s, ok);
    std::string bare = z.substr(0, z.size() - 1), tone = z.substr(z.size() - 1);
    if (format == "pinyin") {
      out.syllables.push_back(Pinyin(bare, ok));
      out.separator = "'";
    } else if (format == "terra") {  // terra_pinyin: xlit 1234 → -/<\, and the neutral tone untyped
      static const std::map<char, std::string> mark = {{'1', "-"}, {'2', "/"}, {'3', "<"}, {'4', "\\"}, {'5', ""}};
      out.syllables.push_back(Pinyin(bare, ok) + mark.at(tone[0]));
      out.separator = "'";
    } else if (format == "bopomofo") {  // zhuyin.yaml keymap_bopomofo
      out.syllables.push_back(Xlit(z, "bpmfdtnlgkhjqxZCSrzcsiuvaoeEAIOUMNKGR12345", "1qaz2wsxedcrfv5tgbyhnujm8ik,9ol.0p;/- 6347"));
      out.separator = "";
    } else if (format == "chasew") {  // chasew's derives: xlit jqxrzcseRI → gkhnZCSooE
      out.syllables.push_back(Xlit(z, "jqxrzcseRI", "gkhnZCSooE"));
      out.separator = " ";
    } else if (format == "chasew-fuzzy") {
      // The short forms chasew's derives accept and its chords type: each syllable ends in its form's digit,
      // so the input needs no delimiter (我試了 = uo32S_41lo12).
      //   one letter          S4    → S_41   derive/^(\w)(\d)$/$1_${2}1/
      //   two letters         uo3   → uo32   derive/^([A-Za-z]{2})(\d)$/$1${2}2/
      //   initial+medial+final duE4 → dE43   derive/^(initial)[iuv](final)(\d)$/$1$2${3}3/  (medial dropped)
      //                        ni/nu/nv + final → n…2                derive/^n[iuv](final)(\d)$/n$1${2}2/
      //   neutral tone typed as the first: lo5 → lo1                 derive/(\w+)5/${1}1/
      std::string c = Xlit(bare, "jqxrzcseRI", "gkhnZCSooE");
      std::string t = tone == "5" ? "1" : tone;
      if (c.size() == 1) out.syllables.push_back(c + "_" + t + "1");
      else if (c.size() == 2) out.syllables.push_back(c + t + "2");
      else if (c.size() == 3 && c[0] == 'n') out.syllables.push_back(std::string{c[0], c[2]} + t + "2");
      else if (c.size() == 3) out.syllables.push_back(std::string{c[0], c[2]} + t + "3");
      else *ok = false;
      out.separator = "";
    } else {
      *ok = false;
    }
  }
  return out;
}

std::string Join(const Spelling& s, size_t count) {
  std::string out;
  for (size_t i = 0; i < count; i++) out += (i ? s.separator : "") + s.syllables[i];
  return out;
}

std::vector<std::string> Split(const std::string& s, char sep) {
  std::vector<std::string> parts;
  std::string part;
  std::istringstream in(s);
  while (std::getline(in, part, sep)) parts.push_back(part);
  if (!s.empty() && s.back() == sep) parts.emplace_back();
  return parts;
}

std::string Json(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

struct Candidate {
  std::string text, comment;
};

std::vector<Candidate> Menu(RimeApi* api, RimeSessionId session, size_t limit) {
  std::vector<Candidate> menu;
  RimeCandidateListIterator it = {};
  if (api->candidate_list_begin(session, &it)) {
    while (menu.size() < limit && api->candidate_list_next(&it)) {
      menu.push_back({it.candidate.text ? it.candidate.text : "", it.candidate.comment ? it.candidate.comment : ""});
    }
    api->candidate_list_end(&it);
  }
  return menu;
}

double Compose(RimeApi* api, RimeSessionId session, const std::string& input) {
  auto t0 = std::chrono::steady_clock::now();
  api->set_input(session, input.c_str());
  RIME_STRUCT(RimeContext, context);
  if (api->get_context(session, &context)) api->free_context(&context);
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

// Bopomofo as typed by hand: syllables apart by spaces or ended by a tone mark (ㄨㄛˇㄒㄧㄝˇ), a neutral
// tone mark before or after its syllable (˙ㄌㄜ or ㄌㄜ˙). A first-tone syllable needs a space or ˉ after it.
std::vector<std::string> Syllables(const std::string& text) {
  std::vector<std::string> out;
  std::string current;
  bool neutral = false;  // a ˙ before the syllable
  auto end = [&] {
    if (!current.empty()) out.push_back(current + (neutral ? "˙" : ""));
    current.clear();
    neutral = false;
  };
  for (uint32_t c : Decode(text)) {
    std::string utf8;
    if (c < 0x80) utf8 = static_cast<char>(c);
    else if (c < 0x800) utf8 = {static_cast<char>(0xC0 | (c >> 6)), static_cast<char>(0x80 | (c & 0x3F))};
    else utf8 = {static_cast<char>(0xE0 | (c >> 12)), static_cast<char>(0x80 | ((c >> 6) & 0x3F)), static_cast<char>(0x80 | (c & 0x3F))};
    if (c == ' ' || c == '\t' || c == U'\u3000') {
      end();
    } else if (c == U'˙' && current.empty()) {
      neutral = true;
    } else if (c == U'ˊ' || c == U'ˇ' || c == U'ˋ' || c == U'˙' || c == U'ˉ') {
      current += utf8;
      end();
    } else {
      current += utf8;
    }
  }
  end();
  return out;
}

struct Scored {
  size_t rime_index = 0;
  double rime = 0, lm = 0;
  bool has_lm = false;
  std::string text;
};

// The sentences of a debug menu (comments "pk i=… rime=… lm=…"), in the filter's order.
std::vector<Scored> Sentences(const std::vector<Candidate>& menu) {
  std::vector<Scored> out;
  for (const Candidate& c : menu) {
    Scored s;
    char lm[32] = {0};
    if (std::sscanf(c.comment.c_str(), "pk i=%zu rime=%lf lm=%31s", &s.rime_index, &s.rime, lm) == 3) {
      s.has_lm = std::strcmp(lm, "-") != 0;
      if (s.has_lm) s.lm = std::atof(lm);
      s.text = c.text;
      out.push_back(s);
    }
  }
  return out;
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}

// --compare: each stdin line is bopomofo, optionally followed by a tab and the text written before it.
// Prints Rime's own order next to the reranked one, the menu as shown, and the time either takes.
int Compare(RimeApi* api, RimeSessionId session, const std::string& format, size_t top) {
  std::string line;
  while (std::getline(std::cin, line)) {
    std::string zhuyin = line, before;
    if (size_t tab = line.find('\t'); tab != std::string::npos) {
      zhuyin = line.substr(0, tab);
      before = line.substr(tab + 1);
    }
    // A line with no bopomofo is the schema's own input, as typed (uo32S_41lo12…), and goes in unchanged.
    bool raw = !zhuyin.empty();
    for (uint32_t c : Decode(zhuyin)) {
      if (c >= 0x3100 && c <= 0x312F) raw = false;
    }
    std::string input, shown_syllables;
    if (raw) {
      input = shown_syllables = zhuyin;
    } else {
      std::vector<std::string> syllables = Syllables(zhuyin);
      if (syllables.empty()) continue;
      bool ok = true;
      Spelling spelling = Spell(format, syllables, &ok);
      for (const std::string& s : syllables) shown_syllables += (shown_syllables.empty() ? "" : " ") + s;
      if (!ok) {
        std::printf("%s\n  cannot spell this as %s input\n\n", shown_syllables.c_str(), format.c_str());
        continue;
      }
      input = Join(spelling, spelling.syllables.size());
    }
    api->set_property(session, "pk_before", before.c_str());

    // Timings, three runs each with the composition cleared: the first reranked run reads every sentence with
    // the model; later ones find them in its cache, as when a composition is shown again.
    std::vector<double> off, on;
    for (int run = 0; run < 3; run++) {
      for (const char* mode : {"0", "1"}) {
        api->set_property(session, "pk_rerank", mode);
        api->set_property(session, "pk_debug", "0");
        api->clear_composition(session);
        (mode[0] == '0' ? off : on).push_back(Compose(api, session, input));
      }
    }
    std::vector<Candidate> shown = Menu(api, session, 12);  // the last run: reranked, as a user sees it
    api->set_property(session, "pk_debug", "1");
    api->clear_composition(session);
    Compose(api, session, input);
    std::vector<Scored> reranked = Sentences(Menu(api, session, 60));
    api->clear_composition(session);

    std::printf("%s\n  input %s", shown_syllables.c_str(), input.c_str());
    if (!before.empty()) std::printf("   after「%s」", before.c_str());
    std::printf("\n");
    if (reranked.empty()) {
      std::printf("  no sentence candidates (a phrase covers the input, or no pk_rerank in this schema)\n");
    } else {
      std::vector<Scored> rime = reranked;
      std::sort(rime.begin(), rime.end(), [](const Scored& a, const Scored& b) { return a.rime_index < b.rime_index; });
      std::printf("  Rime alone                                  │ with pk_rerank\n");
      for (size_t k = 0; k < std::min(top, rime.size()); k++) {
        const Scored &l = rime[k], &r = reranked[k];
        // CJK text is two columns wide in a terminal: pad by characters, not bytes.
        auto pad = [](const std::string& t, size_t width) {
          size_t cols = 0;
          for (uint32_t c : Decode(t)) cols += c < 0x1100 ? 1 : 2;
          return t + std::string(width > cols ? width - cols : 1, ' ');
        };
        char left[64], right[96];
        std::snprintf(left, sizeof left, "%7.2f", l.rime);
        if (r.has_lm)
          std::snprintf(right, sizeof right, "lm %7.2f  (Rime #%zu)", r.lm, r.rime_index);
        else
          std::snprintf(right, sizeof right, "lm       -  (Rime #%zu)", r.rime_index);
        std::printf("  %2zu %s%s │ %s%s%s\n", k + 1, pad(l.text, 32).c_str(), left, pad(r.text, 32).c_str(), right,
                    l.text != r.text && k == 0 ? "  ← changed" : "");
      }
      if (rime.size() > top) std::printf("  … %zu sentences in all\n", rime.size());
    }
    std::printf("  menu:");
    for (size_t k = 0; k < shown.size() && k < 8; k++) std::printf(" %zu.%s", k + 1, shown[k].text.c_str());
    std::printf("\n  per composition: Rime alone %.1f ms; with pk_rerank %.1f ms the first time (the model reads "
                "every sentence), %.1f ms again (cached)\n\n",
                Median(off), on[0], std::min(on[1], on[2]));
  }
  return 0;
}

int main(int argc, char** argv) {
  std::string shared, user, schema, format;
  bool keys = false, plain = false, compare = false;
  long pace = -1;  // --pace MS: type each row's keys MS apart, reranking on, and record nothing
  size_t top = 5;
  long limit = -1;
  std::vector<std::string> files;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--shared" && i + 1 < argc) shared = argv[++i];
    else if (a == "--user" && i + 1 < argc) user = argv[++i];
    else if (a == "--schema" && i + 1 < argc) schema = argv[++i];
    else if (a == "--format" && i + 1 < argc) format = argv[++i];
    else if (a == "--limit" && i + 1 < argc) limit = std::stol(argv[++i]);
    else if (a == "--keys") keys = true;
    else if (a == "--compare") compare = true;
    else if (a == "--pace" && i + 1 < argc) pace = std::stol(argv[++i]);
    else if (a == "--top" && i + 1 < argc) top = std::stoul(argv[++i]);
    else if (a == "--plain") plain = true;  // the menu as a user sees it: no debug comments, extra sentences hidden
    else files.push_back(a);
  }
  if (shared.empty() || user.empty() || schema.empty() || format.empty() || (files.empty() && !compare)) {
    std::fprintf(stderr,
                 "usage: %s --shared DIR --user DIR --schema ID --format pinyin|terra|bopomofo|chasew|chasew-fuzzy "
                 "[--keys] [--limit N] [--plain] FILE.tsv...\n"
                 "       %s ... --compare [--top N] < bopomofo lines (optionally TAB text before)\n",
                 argv[0], argv[0]);
    return 2;
  }

  RimeApi* api = rime_get_api();
  RIME_STRUCT(RimeTraits, traits);
  traits.shared_data_dir = shared.c_str();
  traits.user_data_dir = user.c_str();
  traits.distribution_name = "pk-replay";
  traits.distribution_code_name = "pk-replay";
  traits.distribution_version = "0";
  traits.app_name = "rime.pk-replay";
  traits.min_log_level = 2;  // errors only
  traits.log_dir = "";        // to stderr, not files in /tmp
  api->setup(&traits);
  api->initialize(&traits);
  if (api->start_maintenance(True)) api->join_maintenance_thread();

  RimeSessionId session = api->create_session();
  if (!session || !api->select_schema(session, schema.c_str())) {
    std::fprintf(stderr, "cannot select schema %s\n", schema.c_str());
    return 1;
  }
  const char* debug = plain ? "0" : "1";
  api->set_property(session, "pk_debug", debug);

  if (compare) {
    int status = Compare(api, session, format, top);
    api->destroy_session(session);
    api->finalize();
    return status;
  }

  long rows = 0, skipped = 0, paced_keys = 0;
  for (const std::string& file : files) {
    std::ifstream in(file);
    std::string line;
    std::getline(in, line);  // the header names the columns: sentence, zhuyin, and maybe id and text_before
    std::map<std::string, size_t> column;
    {
      std::vector<std::string> names = Split(line, '\t');
      for (size_t i = 0; i < names.size(); i++) column[names[i]] = i;
    }
    if (!column.count("sentence") || !column.count("zhuyin")) {
      std::fprintf(stderr, "%s: no sentence and zhuyin columns\n", file.c_str());
      return 1;
    }
    for (long number = 2; std::getline(in, line) && (limit < 0 || rows < limit); number++) {
      std::vector<std::string> f = Split(line, '\t');
      auto field = [&](const char* name) -> std::string {
        auto it = column.find(name);
        return it != column.end() && it->second < f.size() ? f[it->second] : std::string();
      };
      const std::string sentence = field("sentence"), zhuyin = field("zhuyin"), before = field("text_before");
      const std::string id = column.count("id") ? field("id") : std::to_string(number);
      if (sentence.empty() || zhuyin.empty()) continue;
      std::vector<std::string> syllables;
      for (const std::string& s : Split(zhuyin, ' ')) {
        if (!s.empty()) syllables.push_back(s);
      }
      bool ok = syllables.size() == Decode(sentence).size();
      Spelling spelling = Spell(format, syllables, &ok);
      if (!ok) {
        skipped++;
        continue;
      }
      const std::string input = Join(spelling, spelling.syllables.size());

      api->clear_composition(session);
      api->set_property(session, "pk_before", before.c_str());
      api->set_property(session, "pk_rerank", "1");
      if (pace >= 0) {  // as typed: one composition per key, MS apart (an energy measurement's workload)
        api->set_property(session, "pk_debug", "0");
        for (size_t i = 0; i < spelling.syllables.size(); i++) {
          Compose(api, session, Join(spelling, i + 1));
          std::this_thread::sleep_for(std::chrono::milliseconds(pace));
          paced_keys++;
        }
        rows++;
        continue;
      }
      double ms = Compose(api, session, input);
      std::vector<Candidate> menu = Menu(api, session, 30);

      std::string keysOff, keysOn;
      if (keys) {
        for (const char* mode : {"0", "1"}) {
          api->set_property(session, "pk_rerank", mode);
          api->set_property(session, "pk_debug", "0");
          api->clear_composition(session);
          std::string times;
          for (size_t i = 0; i < spelling.syllables.size(); i++) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%s%.3f", i ? "," : "", Compose(api, session, Join(spelling, i + 1)));
            times += buf;
          }
          (mode[0] == '0' ? keysOff : keysOn) = "[" + times + "]";
        }
        api->set_property(session, "pk_debug", debug);
      }
      api->clear_composition(session);

      std::cout << "{\"id\":" << Json(id) << ",\"file\":" << Json(file) << ",\"sentence\":" << Json(sentence)
                << ",\"input\":" << Json(input) << ",\"ms\":" << ms;
      if (keys) std::cout << ",\"keys_off_ms\":" << keysOff << ",\"keys_on_ms\":" << keysOn;
      std::cout << ",\"menu\":[";
      for (size_t i = 0; i < menu.size(); i++) {
        std::cout << (i ? "," : "") << "[" << Json(menu[i].text) << "," << Json(menu[i].comment) << "]";
      }
      std::cout << "]}\n";
      rows++;
      if (rows % 100 == 0) std::fprintf(stderr, "%ld rows\n", rows);
    }
  }
  if (pace >= 0) std::printf("{\"paced_keys\":%ld,\"pace_ms\":%ld}\n", paced_keys, pace);
  std::fprintf(stderr, "%ld rows, %ld skipped (bopomofo not one syllable per character, or not spellable)\n", rows, skipped);
  api->destroy_session(session);
  api->finalize();
  return 0;
}
