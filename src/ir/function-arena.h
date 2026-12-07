/*
 * Copyright 2026 WebAssembly Community Group participants
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//
// The module's arena frees nothing until the module is gone, and optimizing a
// function leaves there every node it replaced. While a FunctionArena is in
// scope, what its thread allocates in the module's arena goes to a scratch one
// instead; at its end the function's body is copied to an arena of its own,
// and the scratch memory and the function's previous arena are freed.
//
// The body's nodes move: nothing may hold a pointer to one across this, and
// what is allocated in scope must not be used outside the function's body.
//

#ifndef wasm_ir_function_arena_h
#define wasm_ir_function_arena_h

#include "ir/manipulation.h"
#include "wasm.h"

namespace wasm {

class FunctionArena {
  Module& wasm;
  Function* func;

  static BlockArena& scratch() {
    static thread_local BlockArena arena;
    return arena;
  }

public:
  FunctionArena(Module& wasm, Function* func) : wasm(wasm), func(func) {
    assert(!MixedArena::redirect.from);
    MixedArena::redirect = {&wasm.allocator, &scratch()};
  }

  ~FunctionArena() {
    auto& from = scratch();
    if (from.empty()) {
      MixedArena::redirect = {};
      return;
    }
    if (!func->body || !func->debugLocations.empty() ||
        !func->expressionLocations.empty() ||
        !func->delimiterLocations.empty() || !func->codeAnnotations.empty()) {
      // These refer to the body's nodes, which stay where they are.
      MixedArena::redirect = {};
      if (!func->arena) {
        func->arena = std::make_shared<BlockArena>();
      }
      func->arena->take(from);
      return;
    }
    auto to = std::make_shared<BlockArena>();
    MixedArena::redirect.to = to.get();
    func->body = ExpressionManipulator::copy(func->body, wasm);
    MixedArena::redirect = {};
    func->arena = std::move(to);
    from.clear();
  }
};

} // namespace wasm

#endif // wasm_ir_function_arena_h
