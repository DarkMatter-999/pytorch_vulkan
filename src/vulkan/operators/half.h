#pragma once

#include <ATen/ATen.h>

#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

// float16 support by upcasting: run the float32 kernel, round the result back.
// Conversions go through Tensor.to / copy_, which autograd differentiates, so
// the same wrapper is safe on PrivateUse1 and AutogradPrivateUse1 kernels.
namespace pytorch_vulkan::half {

// Promoting follows PyTorch type promotion (elementwise and reductions).
// Matching needs every floating operand to be float16 (matrix and layer ops),
// and otherwise leaves the kernel to reject the call.
enum class Rule { Promoting, Matching };

namespace detail {

struct Operands {
    bool half = false;        // a Vulkan float16 operand
    bool other = false;       // a Vulkan operand of another floating dtype
    bool sized_half = false;  // ... with at least one dimension
    bool sized_other = false;
    void see(const at::Tensor &t) {
        if (!t.defined() || t.is_cpu() || !t.is_floating_point())
            return;
        const bool is_half = t.scalar_type() == at::kHalf;
        (is_half ? half : other) = true;
        if (t.dim() > 0)
            (is_half ? sized_half : sized_other) = true;
    }
    void see(at::TensorList list) {
        for (const at::Tensor &t : list)
            see(t);
    }
    void see(const c10::List<c10::optional<at::Tensor>> &list) {
        for (const c10::optional<at::Tensor> &t : list)
            see(t);
    }
    void see(const c10::optional<at::Tensor> &t) {
        if (t)
            see(*t);
    }
    template <typename T> void see(const T &) {}
    // Whether PyTorch gives these operands a float16 result.
    bool narrows() const { return !sized_other && (sized_half || !other); }
};

inline at::Tensor widen_tensor(const at::Tensor &t) {
    return t.defined() && t.scalar_type() == at::kHalf ? t.to(at::kFloat) : t;
}

// One argument, converted for the float32 kernel. A mutable tensor (in-place
// self or out) is written back after the call.
template <typename T> struct Argument {
    T value;
    explicit Argument(T original) : value(std::forward<T>(original)) {}
    T get() { return std::forward<T>(value); }
    void write_back() {}
};

template <> struct Argument<const at::Tensor &> {
    at::Tensor value;
    explicit Argument(const at::Tensor &original) : value(widen_tensor(original)) {}
    const at::Tensor &get() { return value; }
    void write_back() {}
};

template <> struct Argument<at::Tensor &> {
    at::Tensor &original;
    at::Tensor value;
    explicit Argument(at::Tensor &target) : original(target), value(widen_tensor(target)) {}
    at::Tensor &get() { return value; }
    void write_back() {
        if (original.scalar_type() != at::kHalf)
            return;
        if (original.sizes() != value.sizes())
            original.resize_(value.sizes());
        original.copy_(value);
    }
};

template <> struct Argument<const c10::optional<at::Tensor> &> {
    c10::optional<at::Tensor> value;
    explicit Argument(const c10::optional<at::Tensor> &original) : value(original) {
        if (value)
            value = widen_tensor(*value);
    }
    const c10::optional<at::Tensor> &get() { return value; }
    void write_back() {}
};

template <> struct Argument<c10::optional<at::ScalarType>> {
    c10::optional<at::ScalarType> value;
    explicit Argument(c10::optional<at::ScalarType> original) : value(original) {
        if (value && *value == at::kHalf)
            value = at::kFloat;
    }
    c10::optional<at::ScalarType> get() { return value; }
    void write_back() {}
};

template <typename T> void see_output(Operands &, c10::optional<at::ScalarType> &, const T &) {}
inline void see_output(Operands &, c10::optional<at::ScalarType> &requested,
                       c10::optional<at::ScalarType> dtype) {
    requested = dtype;
}

inline at::Tensor narrow(const at::Tensor &t) {
    return t.defined() && t.scalar_type() == at::kFloat ? t.to(at::kHalf) : t;
}
template <typename... T> std::tuple<T...> narrow(const std::tuple<T...> &result) {
    return std::apply([](const auto &...t) { return std::make_tuple(narrow(t)...); }, result);
}

// Writable tensors are results, not operands of the promotion.
template <typename Parameter> void see_operand(Operands &operands, const Parameter &value) {
    operands.see(value);
}

} // namespace detail

template <auto F, Rule R> struct Wrap;

template <typename Result, typename... Parameters, Result (*F)(Parameters...), Rule R>
struct Wrap<F, R> {
    static Result call(Parameters... arguments) {
        detail::Operands operands;
        c10::optional<at::ScalarType> requested;
        (
            [&] {
                if constexpr (!std::is_same_v<Parameters, at::Tensor &>)
                    detail::see_operand(operands, arguments);
                detail::see_output(operands, requested, arguments);
            }(),
            ...);
        bool active = operands.half;
        if constexpr (R == Rule::Matching)
            active = active && !operands.other;
        // In-place and out forms also need it for a float16 target.
        (
            [&] {
                if constexpr (std::is_same_v<Parameters, at::Tensor &>)
                    active = active || arguments.scalar_type() == at::kHalf;
            }(),
            ...);
        if (!active)
            return F(std::forward<Parameters>(arguments)...);

        std::tuple<detail::Argument<Parameters>...> wide{
            detail::Argument<Parameters>(std::forward<Parameters>(arguments))...};
        if constexpr (std::is_same_v<Result, at::Tensor &>) {
            std::apply([](auto &...a) { F(a.get()...); (a.write_back(), ...); }, wide);
            return first_target(wide);
        } else {
            Result result = std::apply([](auto &...a) { return F(a.get()...); }, wide);
            const bool keep_wide = requested ? *requested != at::kHalf : !operands.narrows();
            return keep_wide ? result : Result(detail::narrow(result));
        }
    }

  private:
    // The mutable tensor the kernel returns: in-place self, or the out argument.
    template <size_t I = 0, typename Tuple> static at::Tensor &first_target(Tuple &wide) {
        using Parameter = std::tuple_element_t<I, std::tuple<Parameters...>>;
        if constexpr (std::is_same_v<Parameter, at::Tensor &>)
            return std::get<I>(wide).original;
        else
            return first_target<I + 1>(wide);
    }
};

template <auto F> inline constexpr auto promoting = &Wrap<F, Rule::Promoting>::call;
template <auto F> inline constexpr auto matching = &Wrap<F, Rule::Matching>::call;

} // namespace pytorch_vulkan::half
