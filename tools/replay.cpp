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
//   chasew       chasew's internal spelling (its chord composer's)   ZuG4        chasew
//
// --plain leaves pk_debug off: the menu as a user sees it (tools/tune.py needs the debug comments).
// --keys also times each syllable as it is added (the composition after every key), with reranking off and
// on, into "keys_off_ms"/"keys_on_ms".
#include <rime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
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

int main(int argc, char** argv) {
  std::string shared, user, schema, format;
  bool keys = false, plain = false;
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
    else if (a == "--plain") plain = true;  // the menu as a user sees it: no debug comments, extra sentences hidden
    else files.push_back(a);
  }
  if (shared.empty() || user.empty() || schema.empty() || format.empty() || files.empty()) {
    std::fprintf(stderr,
                 "usage: %s --shared DIR --user DIR --schema ID --format pinyin|terra|bopomofo|chasew "
                 "[--keys] [--limit N] FILE.tsv...\n",
                 argv[0]);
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

  long rows = 0, skipped = 0;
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
  std::fprintf(stderr, "%ld rows, %ld skipped (bopomofo not one syllable per character, or not spellable)\n", rows, skipped);
  api->destroy_session(session);
  api->finalize();
  return 0;
}
