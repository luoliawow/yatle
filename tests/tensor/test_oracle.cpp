#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "test_utils.hpp"
#include "tolerance.hpp"
#include "ytl/core/error.hpp"
#include "ytl/tensor.hpp"

#ifndef YATLE_TENSOR_FIXTURE_DIR
#define YATLE_TENSOR_FIXTURE_DIR "tests/tensor/fixtures"
#endif

namespace {

using Fields = std::map<std::string, std::string>;

struct Case {
  Fields fields;

  [[nodiscard]] const std::string &at(const std::string &key) const {
    const auto it = fields.find(key);
    if (it == fields.end()) {
      throw std::runtime_error("fixture case missing key: " + key);
    }
    return it->second;
  }

  [[nodiscard]] bool has(const std::string &key) const {
    return fields.find(key) != fields.end();
  }
};

std::vector<std::string> split(const std::string &text, char delimiter) {
  std::vector<std::string> parts;
  if (text.empty()) {
    return parts;
  }
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t end = text.find(delimiter, begin);
    if (end == std::string::npos) {
      parts.push_back(text.substr(begin));
      break;
    }
    parts.push_back(text.substr(begin, end - begin));
    begin = end + 1;
  }
  return parts;
}

std::vector<Case> load_cases() {
  const std::string path = std::string(YATLE_TENSOR_FIXTURE_DIR) +
                           "/tensor_oracle_v1.txt";
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open fixture file: " + path);
  }
  std::vector<Case> cases;
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line.starts_with('#')) {
      continue;
    }
    if (line == "[case]") {
      cases.emplace_back();
      continue;
    }
    const std::size_t equals = line.find('=');
    if (equals == std::string::npos || cases.empty()) {
      throw std::runtime_error("malformed fixture line: " + line);
    }
    cases.back().fields.emplace(line.substr(0, equals),
                                line.substr(equals + 1));
  }
  return cases;
}

ytl::DType parse_dtype(const std::string &text) {
  if (text == "F32") {
    return ytl::DType::F32;
  }
  if (text == "F64") {
    return ytl::DType::F64;
  }
  if (text == "I64") {
    return ytl::DType::I64;
  }
  if (text == "I32") {
    return ytl::DType::I32;
  }
  if (text == "Bool") {
    return ytl::DType::Bool;
  }
  throw std::runtime_error("unknown dtype in fixture: " + text);
}

ytl::Shape parse_shape(const std::string &text) {
  ytl::Shape shape;
  for (const std::string &part : split(text, ',')) {
    shape.push_back(std::stoll(part));
  }
  return shape;
}

bool parse_bool(const std::string &text) {
  if (text == "true" || text == "True" || text == "1") {
    return true;
  }
  if (text == "false" || text == "False" || text == "0") {
    return false;
  }
  throw std::runtime_error("invalid bool token: " + text);
}

std::pair<std::string, std::string> parse_scalar(const std::string &text) {
  const std::size_t colon = text.find(':');
  if (colon == std::string::npos) {
    throw std::runtime_error("invalid scalar: " + text);
  }
  return {text.substr(0, colon), text.substr(colon + 1)};
}

void apply_via(ytl::Tensor &tensor, const std::string &via) {
  if (via.empty()) {
    return;
  }
  const std::vector<std::string> parts = split(via, ':');
  const std::string &name = parts.front();
  std::vector<std::int64_t> args;
  for (std::size_t i = 1; i < parts.size(); ++i) {
    args.push_back(std::stoll(parts[i]));
  }
  if (name == "transpose") {
    tensor = tensor.transpose(args[0], args[1]);
  } else if (name == "permute") {
    tensor = tensor.permute(args);
  } else if (name == "narrow") {
    tensor = tensor.narrow(args[0], args[1], args[2]);
  } else if (name == "slice") {
    tensor = tensor.slice(args[0], args[1], args[2], args[3]);
  } else if (name == "unsqueeze") {
    tensor = tensor.unsqueeze(args[0]);
  } else if (name == "expand") {
    tensor = tensor.expand(args);
  } else if (name == "squeeze") {
    tensor = tensor.squeeze();
  } else {
    throw std::runtime_error("unknown input_via op: " + name);
  }
}

ytl::Tensor build_tensor(const Case &test_case, const std::string &prefix) {
  const ytl::DType dtype = parse_dtype(test_case.at(prefix + "dtype"));
  const ytl::Shape shape = parse_shape(test_case.at(prefix + "shape"));
  const std::vector<std::string> tokens =
      split(test_case.at(prefix + "values"), ',');
  ytl::Tensor tensor = [&]() -> ytl::Tensor {
    if (dtype == ytl::DType::F32 || dtype == ytl::DType::F64) {
      std::vector<double> values;
      values.reserve(tokens.size());
      for (const std::string &token : tokens) {
        values.push_back(std::stod(token));
      }
      return ytl::from_vector(values, shape, dtype);
    }
    if (dtype == ytl::DType::I64) {
      std::vector<std::int64_t> values;
      values.reserve(tokens.size());
      for (const std::string &token : tokens) {
        values.push_back(std::stoll(token));
      }
      return ytl::from_vector(values, shape, dtype);
    }
    if (dtype == ytl::DType::I32) {
      std::vector<std::int32_t> values;
      values.reserve(tokens.size());
      for (const std::string &token : tokens) {
        values.push_back(static_cast<std::int32_t>(std::stol(token)));
      }
      return ytl::from_vector(values, shape, dtype);
    }
    std::vector<bool> values;
    values.reserve(tokens.size());
    for (const std::string &token : tokens) {
      values.push_back(parse_bool(token));
    }
    return ytl::from_vector(values, shape, dtype);
  }();
  if (test_case.has(prefix + "via")) {
    apply_via(tensor, test_case.at(prefix + "via"));
  }
  return tensor;
}

void expect_values(const ytl::Tensor &actual, ytl::DType dtype,
                   const std::string &encoded) {
  const std::vector<std::string> tokens = split(encoded, ',');
  ASSERT_EQ(static_cast<std::int64_t>(tokens.size()), actual.numel())
      << "fixture value count mismatch";
  if (actual.numel() == 0) {
    return;
  }
  const ytl::Tensor flat = actual.contiguous();
  if (dtype == ytl::DType::F32) {
    const float *data = flat.data_ptr<float>();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const double expected = std::strtod(tokens[i].c_str(), nullptr);
      EXPECT_TRUE(ytl::test::approximately_equal(
          static_cast<double>(data[i]), expected, ytl::test::kF32))
          << "index " << i << " expected " << expected << " actual "
          << data[i];
    }
  } else if (dtype == ytl::DType::F64) {
    const double *data = flat.data_ptr<double>();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const double expected = std::strtod(tokens[i].c_str(), nullptr);
      EXPECT_TRUE(ytl::test::approximately_equal(data[i], expected,
                                                 ytl::test::kF64))
          << "index " << i << " expected " << expected << " actual "
          << data[i];
    }
  } else if (dtype == ytl::DType::I64) {
    const std::int64_t *data = flat.data_ptr<std::int64_t>();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      EXPECT_EQ(data[i], std::stoll(tokens[i])) << "index " << i;
    }
  } else if (dtype == ytl::DType::I32) {
    const std::int32_t *data = flat.data_ptr<std::int32_t>();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      EXPECT_EQ(data[i], static_cast<std::int32_t>(std::stol(tokens[i])))
          << "index " << i;
    }
  } else {
    const bool *data = flat.data_ptr<bool>();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      EXPECT_EQ(data[i], parse_bool(tokens[i])) << "index " << i;
    }
  }
}

void expect_tensor(const ytl::Tensor &actual, const Case &test_case) {
  const ytl::DType expected_dtype = parse_dtype(test_case.at("expected_dtype"));
  const ytl::Shape expected_shape =
      parse_shape(test_case.at("expected_shape"));
  const ytl::Shape expected_stride =
      parse_shape(test_case.at("expected_stride"));
  const std::int64_t expected_offset =
      std::stoll(test_case.at("expected_offset"));
  EXPECT_EQ(actual.dtype(), expected_dtype);
  EXPECT_EQ(actual.device(), ytl::Device::CPU);
  EXPECT_EQ(actual.shape(), expected_shape);
  EXPECT_EQ(actual.strides(), expected_stride);
  EXPECT_EQ(actual.storage_offset(), expected_offset);
  expect_values(actual, expected_dtype, test_case.at("expected_values"));
}

ytl::Tensor run_case(const Case &test_case) {
  const std::string &op = test_case.at("op");
  if (op == "factory_zeros") {
    return ytl::zeros(parse_shape(test_case.at("shape")),
                      parse_dtype(test_case.at("dtype")));
  }
  if (op == "factory_ones") {
    return ytl::ones(parse_shape(test_case.at("shape")),
                     parse_dtype(test_case.at("dtype")));
  }
  if (op == "factory_full") {
    const auto [kind, literal] = parse_scalar(test_case.at("scalar"));
    const ytl::DType dtype = parse_dtype(test_case.at("dtype"));
    const ytl::Shape shape = parse_shape(test_case.at("shape"));
    if (kind == "bool") {
      return ytl::full(shape, parse_bool(literal), dtype);
    }
    if (kind == "int") {
      return ytl::full(shape, std::stoll(literal), dtype);
    }
    return ytl::full(shape, std::stod(literal), dtype);
  }
  if (op == "factory_eye") {
    return ytl::eye(std::stoll(test_case.at("n")),
                    std::stoll(test_case.at("m")),
                    parse_dtype(test_case.at("dtype")));
  }
  if (op == "factory_arange") {
    const ytl::DType dtype = parse_dtype(test_case.at("dtype"));
    if (test_case.at("arange_kind") == "int") {
      return ytl::arange(std::stoll(test_case.at("start")),
                         std::stoll(test_case.at("end")),
                         std::stoll(test_case.at("step")), dtype);
    }
    return ytl::arange(std::stod(test_case.at("start")),
                       std::stod(test_case.at("end")),
                       std::stod(test_case.at("step")), dtype);
  }
  if (op == "convert") {
    return build_tensor(test_case, "input_")
        .to(parse_dtype(test_case.at("target_dtype")));
  }
  if (op == "view") {
    return build_tensor(test_case, "input_")
        .view(parse_shape(test_case.at("args")));
  }
  if (op == "reshape") {
    return build_tensor(test_case, "input_")
        .reshape(parse_shape(test_case.at("args")));
  }
  if (op == "transpose") {
    const ytl::Shape args = parse_shape(test_case.at("args"));
    return build_tensor(test_case, "input_").transpose(args[0], args[1]);
  }
  if (op == "permute") {
    return build_tensor(test_case, "input_")
        .permute(parse_shape(test_case.at("args")));
  }
  if (op == "squeeze") {
    return build_tensor(test_case, "input_").squeeze();
  }
  if (op == "squeeze_dim") {
    return build_tensor(test_case, "input_").squeeze(
        std::stoll(test_case.at("args")));
  }
  if (op == "unsqueeze") {
    return build_tensor(test_case, "input_").unsqueeze(
        std::stoll(test_case.at("args")));
  }
  if (op == "expand") {
    return build_tensor(test_case, "input_")
        .expand(parse_shape(test_case.at("args")));
  }
  if (op == "narrow") {
    const ytl::Shape args = parse_shape(test_case.at("args"));
    return build_tensor(test_case, "input_")
        .narrow(args[0], args[1], args[2]);
  }
  if (op == "slice") {
    const ytl::Shape args = parse_shape(test_case.at("args"));
    return build_tensor(test_case, "input_")
        .slice(args[0], args[1], args[2], args[3]);
  }
  if (op == "contiguous") {
    return build_tensor(test_case, "input_").contiguous();
  }
  if (op == "clone") {
    return build_tensor(test_case, "input_").clone();
  }
  if (op == "copy_") {
    auto dest = build_tensor(test_case, "input_");
    auto source = build_tensor(test_case, "source_");
    dest.copy_(source);
    return dest;
  }
  if (op == "fill_") {
    auto dest = build_tensor(test_case, "input_");
    const auto [kind, literal] = parse_scalar(test_case.at("fill_scalar"));
    if (kind == "bool") {
      dest.fill_(parse_bool(literal));
    } else if (kind == "int") {
      dest.fill_(std::stoll(literal));
    } else {
      dest.fill_(std::stod(literal));
    }
    return dest;
  }
  throw std::runtime_error("unknown fixture op: " + op);
}

TEST(TensorOracle, OfflineFixtureCases) {
  std::vector<Case> cases;
  ASSERT_NO_THROW(cases = load_cases());
  ASSERT_FALSE(cases.empty());
  for (const Case &test_case : cases) {
    const std::string &name = test_case.at("name");
    SCOPED_TRACE(name);
    std::optional<ytl::Tensor> actual;
    ASSERT_NO_THROW(actual = run_case(test_case));
    ASSERT_TRUE(actual.has_value());
    expect_tensor(*actual, test_case);
  }
}

} // namespace
