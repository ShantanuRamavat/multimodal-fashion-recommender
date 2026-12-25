#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "topk.h"

namespace py = pybind11;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(mfr_topk, m) {
    m.doc() = "Exact GPU top-K inner-product search with fused scoring and selection";
    py::class_<TopKStats>(m, "Stats")
        .def_readonly("passes", &TopKStats::passes)
        .def_readonly("retried_users", &TopKStats::retried_users)
        .def_readonly("sample_ms", &TopKStats::sample_ms)
        .def_readonly("score_ms", &TopKStats::score_ms)
        .def_readonly("sort_ms", &TopKStats::sort_ms)
        .def_readonly("other_ms", &TopKStats::other_ms);
    py::class_<TopKIndex>(m, "TopKIndex")
        .def(py::init([](Array items, int max_batch) {
                 if (items.ndim() != 2) throw std::invalid_argument("items must be 2-D");
                 return new TopKIndex(items.data(), (int)items.shape(0), (int)items.shape(1), max_batch);
             }), py::arg("items"), py::arg("max_batch") = 1024)
        .def("search", [](TopKIndex& self, Array users, int k) {
                 if (users.ndim() != 2 || users.shape(1) != self.dim()) throw std::invalid_argument("bad user matrix shape");
                 py::array_t<int32_t> idx({users.shape(0), (py::ssize_t)k});
                 py::array_t<float> score({users.shape(0), (py::ssize_t)k});
                 self.search(users.data(), (int)users.shape(0), k, idx.mutable_data(), score.mutable_data(), false);
                 return py::make_tuple(idx, score);
             }, py::arg("users"), py::arg("k"))
        // Device pointers as integers, so a PyTorch tensor can be searched without a round trip to the host.
        .def("search_device", [](TopKIndex& self, uintptr_t users, int n, int k, uintptr_t idx, uintptr_t score) {
                 return self.search((const float*)users, n, k, (int32_t*)idx, (float*)score, true);
             }, py::arg("users"), py::arg("n"), py::arg("k"), py::arg("idx"), py::arg("score"))
        .def_readwrite("profile", &TopKIndex::profile)
        .def_property_readonly("device_bytes", &TopKIndex::device_bytes);
}
