/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 *
 * This file is part of the ParaS Compiler, a component of the ParaS Ecosystem.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "paras/ParaSSubmitHandler.hpp"
#include "clang/Lex/Lexer.h"
#include <algorithm>
#include <optional>

namespace {
using namespace clang;

// Keep the queue, command group, range, dependencies and lambda captures
// intact. Only a proven pointwise assignment, reduction or matrix loop becomes
// a descriptor factory. Anything else reaches the handler's compile-time guard.
struct Descriptor {
  enum Form { Unary, Binary, Matrix, Reduction } form;
  std::string op;
  std::vector<const Expr *> operands;
};

const Expr *strip(const Expr *e) {
  if (!e)
    return nullptr;
  e = e->IgnoreParenImpCasts();
  if (auto *t = dyn_cast<MaterializeTemporaryExpr>(e))
    return strip(t->getSubExpr());
  if (auto *t = dyn_cast<CXXBindTemporaryExpr>(e))
    return strip(t->getSubExpr());
  if (auto *t = dyn_cast<ExprWithCleanups>(e))
    return strip(t->getSubExpr());
  if (auto *c = dyn_cast<CXXConstructExpr>(e))
    if (c->getConstructor()->isCopyOrMoveConstructor())
      return strip(c->getArg(0));
  return e;
}

bool ref(const Expr *e, const ValueDecl *d) {
  auto *r = dyn_cast_or_null<DeclRefExpr>(strip(e));
  return r && r->getDecl() == d;
}

bool literal(const Expr *e, unsigned value) {
  auto *i = dyn_cast_or_null<IntegerLiteral>(strip(e));
  return i && i->getValue() == value;
}

bool zero(const Expr *e) {
  auto *f = dyn_cast_or_null<FloatingLiteral>(strip(e));
  return literal(e, 0) ||
         (f && f->getValue().isZero() && !f->getValue().isNegative());
}

bool supported(QualType t) {
  t = t.getCanonicalType().getUnqualifiedType();
  const auto *record = t->getAsCXXRecordDecl();
  return t->isSpecificBuiltinType(BuiltinType::Float) ||
         t->isSpecificBuiltinType(BuiltinType::Float16) ||
         t->isSpecificBuiltinType(BuiltinType::BFloat16) ||
         (record && record->getQualifiedNameAsString() == "sycl::half");
}

int rank(QualType type, llvm::StringRef name) {
  auto *spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      type.getNonReferenceType()->getAsCXXRecordDecl());
  if (!spec ||
      spec->getSpecializedTemplate()->getQualifiedNameAsString() != name)
    return 0;
  const auto &arg = spec->getTemplateArgs()[0];
  return arg.getKind() == TemplateArgument::Integral
             ? arg.getAsIntegral().getExtValue()
             : 0;
}

struct Pair {
  const Expr *left, *right;
};

std::optional<Pair> binary(const Expr *e, BinaryOperatorKind op) {
  if (auto *b = dyn_cast_or_null<BinaryOperator>(strip(e)))
    if (b->getOpcode() == op)
      return Pair{b->getLHS(), b->getRHS()};
  // sycl::half arithmetic is expressed using overloaded operators.
  if (auto *c = dyn_cast_or_null<CXXOperatorCallExpr>(strip(e)))
    if (c->getNumArgs() == 2 &&
        c->getOperator() == BinaryOperator::getOverloadedOperator(op) &&
        supported(c->getType()) && c->getType()->isRecordType())
      return Pair{c->getArg(0), c->getArg(1)};
  return {};
}

class Matcher {
  const ParmVarDecl *index;
  int dims;
  ASTContext &ctx;
  const VarDecl *loopVar = nullptr;
  const VarDecl *linearVar = nullptr;
  const ParmVarDecl *reducer = nullptr;

  // No calls, subscripts, volatile reads or references to work-item state may
  // escape the kernel into an address or scalar evaluated once per submission.
  bool invariant(const Expr *e) const {
    e = strip(e);
    if (!e || e->getType().isVolatileQualified() || e->isTypeDependent())
      return false;
    if (auto *r = dyn_cast<DeclRefExpr>(e))
      return r->getDecl() != index && r->getDecl() != loopVar &&
             r->getDecl() != linearVar && r->getDecl() != reducer;
    if (auto *m = dyn_cast<MemberExpr>(e))
      return isa<FieldDecl>(m->getMemberDecl()) &&
             (!m->isArrow() || isa<CXXThisExpr>(strip(m->getBase()))) &&
             invariant(m->getBase());
    if (auto *u = dyn_cast<UnaryOperator>(e))
      return (u->getOpcode() == UO_Minus || u->getOpcode() == UO_Plus) &&
             invariant(u->getSubExpr());
    if (auto *b = dyn_cast<BinaryOperator>(e))
      return (b->getOpcode() == BO_Add || b->getOpcode() == BO_Sub ||
              b->getOpcode() == BO_Mul) &&
             invariant(b->getLHS()) && invariant(b->getRHS());
    return isa<IntegerLiteral, FloatingLiteral, CXXThisExpr>(e);
  }

  bool component(const Expr *e, unsigned axis) const {
    auto *c = dyn_cast_or_null<CXXOperatorCallExpr>(strip(e));
    return c && c->getOperator() == OO_Subscript && c->getNumArgs() == 2 &&
           ref(c->getArg(0), index) && literal(c->getArg(1), axis);
  }

  bool linear(const Expr *e) {
    e = strip(e);
    if (linearVar && ref(e, linearVar))
      return true;
    if (auto *c = dyn_cast<CXXMemberCallExpr>(e)) {
      auto *m = c->getMethodDecl();
      if (!m || !ref(c->getImplicitObjectArgument(), index))
        return false;
      if (isa<CXXConversionDecl>(m))
        return dims == 1 && c->getType()->isIntegerType();
      if (!m->getIdentifier())
        return false;
      return (m->getName() == "get_linear_id" && c->getNumArgs() == 0) ||
             (dims == 1 && m->getName() == "get_id" && c->getNumArgs() == 1 &&
              literal(c->getArg(0), 0));
    }
    if (dims == 1)
      return ref(e, index) || component(e, 0);

    // Only flatten row-major subscripts. Check the captured multipliers
    // against the actual range once per launch, including named ranges.
    std::vector<std::pair<int, const Expr *>> checks;
    for (int axis = dims - 1; axis > 0; --axis) {
      auto add = binary(e, BO_Add);
      if (!add || !component(add->right, axis))
        return false;
      auto mul = binary(add->left, BO_Mul);
      if (!mul || !invariant(mul->right) ||
          !mul->right->getType()->isIntegerType())
        return false;
      checks.emplace_back(axis, strip(mul->right));
      e = mul->left;
    }
    if (!component(e, 0))
      return false;
    for (auto [axis, multiplier] : checks) {
      auto &known = strides[axis];
      if (known) {
        auto *r = dyn_cast<DeclRefExpr>(known);
        auto *i = dyn_cast<IntegerLiteral>(known);
        if (!(r && ref(multiplier, r->getDecl())) &&
            !(i && i->getValue().getActiveBits() <= 32 &&
              literal(multiplier, i->getValue().getZExtValue())))
          return false;
      }
      known = multiplier;
    }
    return true;
  }

  const ArraySubscriptExpr *array(const Expr *e) const {
    auto *a = dyn_cast_or_null<ArraySubscriptExpr>(strip(e));
    if (!a || !supported(a->getType()) || a->getType().isVolatileQualified() ||
        !invariant(a->getBase()))
      return nullptr;
    return a;
  }

  const Expr *base(const Expr *e) {
    auto *a = array(e);
    return a && linear(a->getIdx()) ? strip(a->getBase()) : nullptr;
  }

  static const VarDecl *variable(const Stmt *s) {
    auto *decl = dyn_cast_or_null<DeclStmt>(s);
    return decl && decl->isSingleDecl()
               ? dyn_cast<VarDecl>(decl->getSingleDecl())
               : nullptr;
  }

  // sum = 0; for (size_t k=0; k<K; ++k) sum += A[row*K+k]*B[k*N+col];
  // C[row*N+col] = sum;  The runtime checks N against the actual range.
  std::optional<Descriptor> matrix(const CompoundStmt *body) {
    if (dims != 2 || body->size() != 3)
      return {};
    auto it = body->body_begin();
    auto *acc = variable(*it++);
    auto *loop = dyn_cast<ForStmt>(*it++);
    auto out = binary(dyn_cast<Expr>(*it), BO_Assign);
    if (!acc || !acc->hasLocalStorage() || !acc->hasInit() ||
        !zero(acc->getInit()) ||
        !acc->getType()->isSpecificBuiltinType(BuiltinType::Float) ||
        acc->getType().isVolatileQualified() || !loop || !out ||
        !ref(out->right, acc))
      return {};
    loopVar = variable(loop->getInit());
    auto cmp = binary(loop->getCond(), BO_LT);
    auto *inc = dyn_cast_or_null<UnaryOperator>(loop->getInc());
    if (!loopVar || !loopVar->hasLocalStorage() || !loopVar->hasInit() ||
        !literal(loopVar->getInit(), 0) ||
        loopVar->getType().isVolatileQualified() || !cmp ||
        !ref(cmp->left, loopVar) || !invariant(cmp->right) || !inc ||
        !inc->isIncrementOp() || !ref(inc->getSubExpr(), loopVar))
      return {};
    auto *stmt = loop->getBody();
    if (auto *block = dyn_cast<CompoundStmt>(stmt)) {
      if (block->size() != 1)
        return {};
      stmt = *block->body_begin();
    }
    auto sum = binary(dyn_cast<Expr>(stmt), BO_AddAssign);
    if (!sum || !ref(sum->left, acc))
      return {};
    auto product = binary(sum->right, BO_Mul);
    if (!product)
      return {};
    auto *a = array(product->left), *b = array(product->right),
         *c = array(out->left);
    if (!a || !b || !c)
      return {};
    for (auto *v : {a, b, c})
      if (!v->getType()->isSpecificBuiltinType(BuiltinType::Float))
        return {};
    auto offset = [](auto *a) -> std::optional<Pair> {
      return binary(a->getIdx(), BO_Add);
    };
    auto ai = offset(a), bi = offset(b), ci = offset(c);
    if (bi && ref(bi->right, loopVar)) {
      std::swap(a, b);
      std::swap(ai, bi);
    }
    if (!ai || !bi || !ci || !ref(ai->right, loopVar) ||
        !component(bi->right, 1) || !component(ci->right, 1))
      return {};
    auto ar = binary(ai->left, BO_Mul), br = binary(bi->left, BO_Mul),
         cr = binary(ci->left, BO_Mul);
    if (!ar || !br || !cr || !component(ar->left, 0) ||
        !ref(br->left, loopVar) || !component(cr->left, 0))
      return {};
    auto extent = [&](const Expr *raw, const Expr *stride) -> const Expr * {
      auto *value = strip(raw);
      if (!invariant(value))
        return nullptr;
      if (auto *r = dyn_cast<DeclRefExpr>(value))
        return value->getType()->isUnsignedIntegerType() &&
                       ref(stride, r->getDecl())
                   ? value
                   : nullptr;
      if (auto *i = dyn_cast<IntegerLiteral>(value);
          i && i->getValue().getActiveBits() <= 31 &&
          literal(stride, i->getValue().getZExtValue()))
        return value;
      return nullptr;
    };
    auto *k = extent(cmp->right, ar->right);
    auto *n = extent(cr->right, br->right);
    if (!k || !n)
      return {};
    // With a narrower counter, prove that the increment and j*N fit.
    if (!ctx.hasSameType(loopVar->getType(), ctx.getSizeType())) {
      auto *rows = dyn_cast<IntegerLiteral>(k);
      auto *cols = dyn_cast<IntegerLiteral>(n);
      if (!loopVar->getType()->isSpecificBuiltinType(BuiltinType::Int) ||
          !rows || !cols ||
          rows->getValue().getZExtValue() * cols->getValue().getZExtValue() >
              INT32_MAX)
        return {};
    }
    return Descriptor{Descriptor::Matrix,
                      "",
                      {a->getBase(), b->getBase(), c->getBase(), k, n}};
  }

public:
  const Expr *strides[3]{};

  Matcher(const ParmVarDecl *p, int dims, ASTContext &ctx)
      : index(p), dims(dims), ctx(ctx) {}

  std::optional<Descriptor> match(const LambdaExpr *lambda) {
    auto *body = dyn_cast<CompoundStmt>(lambda->getBody());
    if (!body || body->body_empty())
      return {};
    auto *call = lambda->getCallOperator();
    if (call->getNumParams() == 1 && body->size() == 3)
      return matrix(body);
    if (call->getNumParams() == 2)
      reducer = call->getParamDecl(1);
    if (body->size() == 2) {
      auto *v = variable(body->body_front());
      if (!v || !v->hasLocalStorage() || !v->hasInit() ||
          v->getType().isVolatileQualified() ||
          !ctx.hasSameUnqualifiedType(v->getType(), ctx.getSizeType()) ||
          !linear(v->getInit()))
        return {};
      linearVar = v;
    } else if (body->size() != 1)
      return {};
    auto *e = dyn_cast<Expr>(body->body_back());
    if (!e)
      return {};
    if (call->getNumParams() == 2) {
      const Expr *input = nullptr;
      if (auto plus = binary(e, BO_AddAssign); plus && ref(plus->left, reducer))
        input = base(plus->right);
      if (auto *c = dyn_cast<CallExpr>(strip(e)); c && c->getNumArgs() == 1) {
        auto *member =
            dyn_cast<CXXDependentScopeMemberExpr>(strip(c->getCallee()));
        if (member && !member->isImplicitAccess() &&
            member->getMember().isIdentifier() &&
            member->getMember().getAsString() == "combine" &&
            ref(member->getBase(), reducer))
          input = base(c->getArg(0));
      }
      if (input)
        return Descriptor{Descriptor::Reduction, "", {input}};
      return {};
    }
    auto assign = binary(e, BO_Assign);
    if (!assign)
      return {};
    auto *out = base(assign->left);
    if (!out)
      return {};
    auto *rhs = strip(assign->right);
    if (rhs->isTypeDependent())
      return {};
    const Expr *value = rhs;
    if (auto *cast = dyn_cast<ExplicitCastExpr>(value)) {
      if (!supported(cast->getType()) ||
          !ctx.hasSameUnqualifiedType(cast->getType(), assign->left->getType()))
        return {};
      value = strip(cast->getSubExpr());
    }
    // sycl::half uses a converting constructor and operator float.
    if (auto *ctor = dyn_cast<CXXConstructExpr>(value);
        ctor && ctor->getNumArgs() == 1 && supported(ctor->getType()))
      value = strip(ctor->getArg(0));
    else if (auto *c = dyn_cast<CXXMemberCallExpr>(value);
             c && isa_and_nonnull<CXXConversionDecl>(c->getMethodDecl()) &&
             c->getType()->isSpecificBuiltinType(BuiltinType::Float))
      value = c->getImplicitObjectArgument();
    if (auto *a = base(value))
      return Descriptor{Descriptor::Unary, "cast", {a, out}};
    if (!ctx.hasSameUnqualifiedType(rhs->getType(), assign->left->getType()))
      return {};
    for (auto [code, name] : {std::pair{BO_Add, "add"},
                              {BO_Sub, "sub"},
                              {BO_Mul, "mul"},
                              {BO_Div, "div"}}) {
      auto pair = binary(rhs, code);
      if (!pair)
        continue;
      auto *a = base(pair->left), *b = base(pair->right);
      if (!a)
        return {};
      if (b)
        return Descriptor{Descriptor::Binary, name, {a, b, out}};
      if (code != BO_Add && code != BO_Sub)
        return {};
      auto scale = binary(pair->right, BO_Mul);
      if (!scale)
        return {};
      auto *scalar = scale->left;
      b = base(scale->right);
      if (!b) {
        b = base(scale->left);
        scalar = scale->right;
      }
      if (b && invariant(scalar) &&
          scalar->getType()->isSpecificBuiltinType(BuiltinType::Float))
        return Descriptor{Descriptor::Binary, name, {a, b, out, scalar}};
      return {};
    }
    if (auto *cond = dyn_cast<ConditionalOperator>(rhs)) {
      auto positive = binary(cond->getCond(), BO_GT);
      if (positive && zero(positive->right) && zero(cond->getFalseExpr())) {
        auto *a = dyn_cast_or_null<DeclRefExpr>(base(positive->left));
        if (a && ref(base(cond->getTrueExpr()), a->getDecl()))
          return Descriptor{Descriptor::Unary, "relu", {a, out}};
      }
    }
    if (auto *u = dyn_cast<UnaryOperator>(rhs); u && u->getOpcode() == UO_Minus)
      if (auto *a = base(u->getSubExpr()))
        return Descriptor{Descriptor::Unary, "neg", {a, out}};
    auto *c = dyn_cast<CallExpr>(rhs);
    if (!c || !c->getDirectCallee() || !c->getNumArgs())
      return {};
    auto name = c->getDirectCallee()->getQualifiedNameAsString();
    auto *a = base(c->getArg(0));
    if (!a)
      return {};
    for (auto op :
         {"sqrt", "exp", "tanh", "abs", "fabs", "min", "max", "fmin", "fmax"}) {
      if (name != std::string("sycl::") + op &&
          name != std::string("std::") + op)
        continue;
      const std::string id = op;
      if (id == "max" || id == "min" || id == "fmin" || id == "fmax") {
        if (c->getNumArgs() != 2)
          return {};
        if (auto *b = base(c->getArg(1)))
          return Descriptor{Descriptor::Binary, id, {a, b, out}};
        // std::max(x, 0) preserves a first-operand NaN or negative zero.
        if (name == "sycl::max" && zero(c->getArg(1)))
          return Descriptor{Descriptor::Unary, "relu", {a, out}};
      } else if (c->getNumArgs() == 1) {
        return Descriptor{
            Descriptor::Unary, id == "fabs" ? "abs" : id, {a, out}};
      }
    }
    return {};
  }
};
std::string describeGaudi(const CallExpr &call, const LambdaExpr *lambda,
                          ASTContext &ctx) {
  auto *fn = lambda->getCallOperator();
  if (fn->getNumParams() < 1 || fn->getNumParams() > 2)
    return {};
  if (fn->getNumParams() == 2) {
    if (call.getNumArgs() != 3)
      return {};
    const auto *red = call.getArg(1)->getType()->getAsCXXRecordDecl();
    if (!red ||
        red->getQualifiedNameAsString() != "sycl::detail::reduction_desc")
      return {};
  }
  auto *param = fn->getParamDecl(0);
  auto rangeType = call.getArg(0)->getType();
  int dims = rank(rangeType, "sycl::range");
  if (rangeType->isIntegerType())
    dims = 1;
  if (!dims || dims > 3 ||
      (rank(param->getType(), "sycl::id") != dims &&
       rank(param->getType(), "sycl::item") != dims &&
       !(dims == 1 &&
         ctx.hasSameUnqualifiedType(param->getType(), ctx.getSizeType()))))
    return {};
  Matcher matcher(param, dims, ctx);
  auto desc = matcher.match(lambda);
  if (!desc)
    return {};
  auto source = [&](SourceRange range) {
    return Lexer::getSourceText(CharSourceRange::getTokenRange(range),
                                ctx.getSourceManager(), ctx.getLangOpts())
        .str();
  };
  auto captures = source(lambda->getIntroducerRange());
  if (captures.empty())
    return {};
  std::string result = "::paras_gaudi::detail::kernel{" + captures +
                       (matcher.strides[1] ? "(const auto &__paras_range) { "
                                           : "(const auto &) { ");
  for (int axis = 1; axis < dims; ++axis) {
    if (auto *stride = matcher.strides[axis]) {
      if (stride->getBeginLoc().isMacroID() || stride->getEndLoc().isMacroID())
        return {};
      auto value = source(stride->getSourceRange());
      if (value.empty())
        return {};
      result += "::paras_gaudi::detail::check_extent(__paras_range[" +
                std::to_string(axis) + "], (" + value + ")); ";
    }
  }
  result += "return ";
  if (desc->form != Descriptor::Reduction) {
    result += "::paras_gaudi::detail::";
    if (desc->form == Descriptor::Matrix)
      result += "matmul(";
    else
      result += (desc->form == Descriptor::Unary ? "unary(" : "binary(") +
                std::string("::paras_gaudi::op::") + desc->op + ", ";
  }
  bool first = true;
  for (auto *arg : desc->operands) {
    if (arg->getBeginLoc().isMacroID() || arg->getEndLoc().isMacroID())
      return {};
    auto text = source(arg->getSourceRange());
    if (text.empty())
      return {};
    if (!first)
      result += ", ";
    first = false;
    result += "(" + text + ")";
  }
  if (desc->form != Descriptor::Reduction)
    result += ")";
  result += "; }}";
  // Keep locations in subsequent user code stable across multiline kernels.
  auto original = source(lambda->getSourceRange());
  auto lines = std::count(original.begin(), original.end(), '\n');
  auto emitted = std::count(result.begin(), result.end(), '\n');
  if (lines > emitted)
    result.append(lines - emitted, '\n');
  return result;
}
} // namespace

void SubmitFunctionCallback::lowerGaudi(const clang::CallExpr &call,
                                        clang::ASTContext &ctx) {
  using namespace clang;
  if (call.getNumArgs() < 2 || call.getNumArgs() > 3 ||
      call.isInstantiationDependent())
    return;
  auto *lambda =
      dyn_cast_or_null<LambdaExpr>(strip(call.getArg(call.getNumArgs() - 1)));
  if (!lambda || lambda->getBeginLoc().isMacroID() ||
      lambda->getEndLoc().isMacroID() ||
      ctx.getSourceManager().isInSystemHeader(lambda->getBeginLoc()))
    return;
  auto replacement = describeGaudi(call, lambda, ctx);
  const auto key = lambda->getBeginLoc().getRawEncoding();
  auto [it, inserted] = gaudiSites.try_emplace(
      key, GaudiSite{lambda->getSourceRange(), replacement});
  // One unsupported or conflicting instantiation vetoes the entire edit.
  // The original lambda then reaches the normal rejection or fallback path.
  if (!inserted && it->second.replacement != replacement)
    it->second.replacement.clear();
}

void SubmitFunctionCallback::applyGaudiRewrites() {
  for (auto &[location, site] : gaudiSites)
    if (!site.replacement.empty())
      rewriter.ReplaceText(site.range, site.replacement);
  gaudiSites.clear();
}
