/* Lua binding: local pk = package.loadlib(path, "luaopen_pksentence")()
 *
 *   local model, err = pk.load("/path/sentence.bin")                    -- backend chosen by the file
 *   local model, err = pk.open("/path/sentence.gguf", "llama", "auto")  -- path, backend, device
 *   model:describe()  -- "llama.cpp on Vulkan0 (…)"
 *   pk.devices()      -- the ggml devices, one per line; nil without llama.cpp
 *   pk.load_backend("/path/libggml-openvino.so")  -- true on success, before pk.open
 *   local scores = model:score(before, { "句子一", "句子二" })  -- log10 P each, false when unreadable
 *   model:trim()      -- between compositions
 *   model:context()   -- tokens the model reads at most
 */
#include <lauxlib.h>
#include <lua.h>
#include <math.h>
#include <stdlib.h>

#include "pksentence.h"

#define PK_MT "pksentence.model"

static pk_model** check_model(lua_State* L) {
  pk_model** ud = (pk_model**)luaL_checkudata(L, 1, PK_MT);
  if (!*ud) luaL_error(L, "pksentence: model already freed");
  return ud;
}

static int push_model(lua_State* L, const char* backend, const char* path, const char* device) {
  char error[512] = {0};
  pk_model* model = pk_open(backend, path, device, error, sizeof error);
  if (!model) {
    lua_pushnil(L);
    lua_pushfstring(L, "pksentence: %s", error[0] ? error : path);
    return 2;
  }
  pk_model** ud = (pk_model**)lua_newuserdata(L, sizeof(pk_model*));
  *ud = model;
  luaL_setmetatable(L, PK_MT);
  return 1;
}

static int l_load(lua_State* L) { return push_model(L, NULL, luaL_checkstring(L, 1), NULL); }

static int l_open(lua_State* L) {
  const char* path = luaL_checkstring(L, 1);
  const char* backend = luaL_optstring(L, 2, NULL);
  const char* device = luaL_optstring(L, 3, NULL);
  return push_model(L, backend, path, device);
}

static int l_devices(lua_State* L) {
  int needed = pk_devices(NULL, 0);
  if (needed < 0) {
    lua_pushnil(L);
    return 1;
  }
  char* text = (char*)malloc((size_t)needed + 1);
  if (!text) return luaL_error(L, "pksentence: out of memory");
  pk_devices(text, (size_t)needed + 1);
  lua_pushstring(L, text);
  free(text);
  return 1;
}

static int l_load_backend(lua_State* L) {
  lua_pushboolean(L, pk_load_backend(luaL_checkstring(L, 1)) == 0);
  return 1;
}

static int l_score(lua_State* L) {
  pk_model* model = *check_model(L);
  const char* before = luaL_optstring(L, 2, "");
  luaL_checktype(L, 3, LUA_TTABLE);
  size_t n = lua_rawlen(L, 3);
  lua_createtable(L, (int)n, 0);
  if (n == 0) return 1;

  const char** sentences = (const char**)calloc(n, sizeof(char*));
  double* out = (double*)calloc(n, sizeof(double));
  if (!sentences || !out) {
    free(sentences);
    free(out);
    return luaL_error(L, "pksentence: out of memory");
  }
  /* The strings stay on the stack (in the table) for the call. */
  for (size_t i = 0; i < n; i++) {
    lua_rawgeti(L, 3, (int)i + 1);
    sentences[i] = lua_type(L, -1) == LUA_TSTRING ? lua_tostring(L, -1) : NULL;
    lua_pop(L, 1);
  }
  int scored = pk_score(model, before, sentences, n, out);
  for (size_t i = 0; i < n; i++) {
    if (scored < 0 || isnan(out[i]))
      lua_pushboolean(L, 0);
    else
      lua_pushnumber(L, out[i]);
    lua_rawseti(L, -2, (int)i + 1);
  }
  free(sentences);
  free(out);
  return 1;
}

static int l_trim(lua_State* L) {
  pk_trim(*check_model(L));
  return 0;
}

static int l_context(lua_State* L) {
  lua_pushinteger(L, pk_context(*check_model(L)));
  return 1;
}

static int l_describe(lua_State* L) {
  lua_pushstring(L, pk_describe(*check_model(L)));
  return 1;
}

static int l_gc(lua_State* L) {
  pk_model** ud = (pk_model**)luaL_checkudata(L, 1, PK_MT);
  pk_free(*ud);
  *ud = NULL;
  return 0;
}

static const luaL_Reg model_methods[] = {
    {"score", l_score}, {"trim", l_trim}, {"context", l_context}, {"describe", l_describe}, {NULL, NULL}};

static const luaL_Reg module_functions[] = {
    {"load", l_load}, {"open", l_open}, {"devices", l_devices}, {"load_backend", l_load_backend}, {NULL, NULL}};

__attribute__((visibility("default"))) int luaopen_pksentence(lua_State* L) {
  if (luaL_newmetatable(L, PK_MT)) {
    lua_pushcfunction(L, l_gc);
    lua_setfield(L, -2, "__gc");
    luaL_newlib(L, model_methods);
    lua_setfield(L, -2, "__index");
  }
  lua_pop(L, 1);
  luaL_newlib(L, module_functions);
  return 1;
}
