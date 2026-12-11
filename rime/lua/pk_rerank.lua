-- pk_rerank: reorders Rime's sentence candidates by Project Key's character-level GPT-2 sentence model.
--
-- Works with any schema whose translator makes sentences (script_translator: pinyin, bopomofo, zhuyin…).
-- The patch every schema can include is pk_rerank.yaml; its settings:
--   translator/max_sentences: 10          -- librime >= 1.17: several sentence candidates to choose from
--   engine/filters: lua_filter@*pk_rerank@pk_rerank
--   pk_rerank:
--     model: pk/sentence.bin   -- relative paths are looked up in the user, then the shared data directory
--     library: lua/pksentence.so
--     weight: 8.0              -- how much log10 P(sentence) adds to the sentence's own log10 weight
--     margin: 0.0              -- how far (fused, log10) a sentence must beat Rime's first one to replace it
--     skip_gap: 0              -- leave the order alone when Rime's first leads its second by this (log10); 0: never
--     max_candidates: 10       -- sentences read at most
--     show_sentences: 2        -- sentences shown after reranking; the rest are dropped from the menu
--     window: 20               -- candidates read to find them; sentences are reordered among their own slots
--     opencc: ""               -- e.g. pk/s2twp.json for schemas whose dictionary is Simplified: the model reads
--                              -- Traditional (Taiwan) only. Text a simplifier filter made is read before it anyway.
--
-- Context properties (set by a front end or tools/replay.cpp through RimeSetProperty):
--   pk_before  text written before the composition; when absent the commit history is used
--   pk_rerank  "0" turns reranking off for the session (a baseline to compare against)
--   pk_debug   "1" writes "pk i=<Rime's index> rime=<log10 weight> lm=<log10 P>" into each sentence's comment
--   pk_weight, pk_margin, pk_skip_gap, pk_show  override the schema's values, for tuning without redeploying

local LN10 = math.log(10)

-- One model for every session and schema: it is ~30 MB of mapped weights and its cache.
local shared = { model = nil, tried = {}, error = nil }

local function readable(path)
  local f = io.open(path, "rb")
  if f then
    f:close()
    return true
  end
  return false
end

local function resolve(path)
  if path:sub(1, 1) == "/" then
    return readable(path) and path or nil
  end
  for _, dir in ipairs({ rime_api.get_user_data_dir(), rime_api.get_shared_data_dir() }) do
    local full = dir .. "/" .. path
    if readable(full) then
      return full
    end
  end
  return nil
end

local function load_model(library, model_path)
  local key = library .. "\0" .. model_path
  if shared.model and shared.key == key then
    return shared.model
  end
  if shared.tried[key] then
    return nil
  end
  shared.tried[key] = true
  local lib = resolve(library)
  local file = resolve(model_path)
  if not lib or not file then
    log.error("pk_rerank: missing " .. (lib and model_path or library))
    return nil
  end
  local open, err = package.loadlib(lib, "luaopen_pksentence")
  if not open then
    log.error("pk_rerank: " .. tostring(err))
    return nil
  end
  local pk = open()
  local model, why = pk.load(file)
  if not model then
    log.error("pk_rerank: " .. tostring(why))
    return nil
  end
  shared.model, shared.key = model, key
  log.info("pk_rerank: loaded " .. file .. " (context " .. model:context() .. ")")
  return model
end

local function number(config, key, default)
  local v = config:get_double(key)
  if v == nil then
    return default
  end
  return v
end

local function override(context, name, value)
  local p = context:get_property(name)
  local v = p ~= "" and tonumber(p) or nil
  return v or value
end

-- What was written before the composition, oldest first.
local function text_before(context)
  local before = context:get_property("pk_before")
  if before ~= "" then
    return before
  end
  local parts, length = {}, 0
  for _, record in context.commit_history:iter() do
    if record.type == "thru" then
      break -- a key the engine passed on (arrows, Return…): what came before may no longer be next to the cursor
    end
    table.insert(parts, 1, record.text)
    length = length + select(2, (record.text or ""):gsub("[^\128-\191]", "")) -- characters (Lua 5.2 has no utf8)
    if length >= 62 then
      break
    end
  end
  return table.concat(parts)
end

local M = {}

function M.init(env)
  local config = env.engine.schema.config
  local ns = env.name_space:gsub("^%*", "") -- lua_filter@*pk_rerank without @name_space gives "*pk_rerank"
  env.weight = number(config, ns .. "/weight", 8.0)
  env.margin = number(config, ns .. "/margin", 0.0)
  env.skip_gap = number(config, ns .. "/skip_gap", 0)
  env.max_candidates = config:get_int(ns .. "/max_candidates") or 10
  env.show_sentences = config:get_int(ns .. "/show_sentences") or 2
  env.window = math.max(config:get_int(ns .. "/window") or 2 * env.max_candidates, env.max_candidates)
  local cc = config:get_string(ns .. "/opencc")
  if cc and cc ~= "" then
    env.opencc = Opencc(cc)
    if not env.opencc then
      log.error("pk_rerank: cannot load opencc config " .. cc)
    end
  end
  local library = config:get_string(ns .. "/library") or "lua/pksentence.so"
  local model_path = config:get_string(ns .. "/model") or "pk/sentence.bin"
  env.model = load_model(library, model_path)
  -- Between compositions the cache keeps only what the last call read.
  env.commit_notifier = env.engine.context.commit_notifier:connect(function()
    if env.model then
      env.model:trim()
    end
  end)
end

function M.fini(env)
  if env.commit_notifier then
    env.commit_notifier:disconnect()
  end
end

-- The candidate a filter before this one (simplifier, uniquifier…) wrapped, which keeps the translator's type,
-- text and weight.
local function genuine(cand)
  return cand:get_genuine() or cand
end

-- The text the model reads: the translator's, made Traditional when the dictionary is not.
local function model_text(env, text)
  if env.opencc and text ~= "" then
    return env.opencc:convert(text) or text
  end
  return text
end

function M.func(input, env)
  local context = env.engine.context
  if not env.model or context:get_property("pk_rerank") == "0" then
    for cand in input:iter() do
      yield(cand)
    end
    return
  end

  -- The first `window` candidates, and the slots of the sentences among them.
  local buffer, slots, sentences = {}, {}, {}
  for cand in input:iter() do
    table.insert(buffer, cand)
    local g = genuine(cand)
    if g.type == "sentence" and #sentences < env.max_candidates then
      table.insert(slots, #buffer)
      table.insert(sentences, cand)
    end
    if #buffer >= env.window then
      break
    end
  end

  local debug = context:get_property("pk_debug") == "1"
  if #sentences > 1 or (debug and #sentences == 1) then
    local weight = override(context, "pk_weight", env.weight)
    local margin = override(context, "pk_margin", env.margin)
    local skip_gap = override(context, "pk_skip_gap", env.skip_gap)

    local texts, rime = {}, {}
    for i, cand in ipairs(sentences) do
      local g = genuine(cand)
      texts[i] = model_text(env, g.text)
      local s = g:to_sentence()
      rime[i] = s and s.weight / LN10 or 0
    end
    local gated = skip_gap > 0 and #sentences > 1 and rime[1] - rime[2] >= skip_gap
    local lm = {}
    if not gated then
      lm = env.model:score(model_text(env, text_before(context)), texts)
    end

    -- Fused score; when the model cannot read every sentence, Rime's order stays.
    local fused, readable_count = {}, 0
    for i = 1, #sentences do
      if lm[i] then
        fused[i] = rime[i] + weight * lm[i]
        readable_count = readable_count + 1
      end
      if debug then
        genuine(sentences[i]).comment = -- the genuine candidate: a shadow one shows its comment
          string.format("pk i=%d rime=%.4f lm=%s", i, rime[i], lm[i] and string.format("%.4f", lm[i]) or "-")
      end
    end

    if readable_count == #sentences and #sentences > 1 then
      local order = {}
      for i = 1, #sentences do
        order[i] = i
      end
      table.sort(order, function(a, b)
        if fused[a] ~= fused[b] then
          return fused[a] > fused[b]
        end
        return a < b
      end)
      -- Rime's first stays first unless another beats it by the margin.
      if order[1] ~= 1 and fused[order[1]] - fused[1] < margin then
        for k = 1, #order do
          if order[k] == 1 then
            table.remove(order, k)
            break
          end
        end
        table.insert(order, 1, 1)
      end
      for k, i in ipairs(order) do
        buffer[slots[k]] = sentences[i]
      end
    end
  end

  -- All the sentences were read; only the best `show_sentences` are shown (debug shows them all).
  local show = debug and math.huge or override(context, "pk_show", env.show_sentences)
  local shown = 0
  local function emit(cand)
    if genuine(cand).type == "sentence" then
      if shown >= show then
        return
      end
      shown = shown + 1
    end
    yield(cand)
  end
  for _, cand in ipairs(buffer) do
    emit(cand)
  end
  for cand in input:iter() do
    emit(cand)
  end
end

return M
