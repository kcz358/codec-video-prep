#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <x265.h>
#include "codec_export.h"
#include <vector>
#include <string>

struct EncoderState {
    x265_param* param = nullptr;
    x265_encoder* encoder = nullptr;
    x265_picture input, output;
    std::vector<uint8_t> planar;
    bool drained = false;
    ~EncoderState() {
        if (encoder) x265_encoder_close(encoder);
        if (param) x265_param_free(param);
    }
};

static EncoderState* state(PyObject* capsule) {
    return static_cast<EncoderState*>(PyCapsule_GetPointer(capsule, "codec.x265"));
}

static void destroy(PyObject* capsule) { delete state(capsule); }

static PyObject* create(PyObject*, PyObject* args, PyObject* kwargs) {
    int width, height, fpsNum, fpsDen, threads = 1, frameThreads = 1;
    int wpp = 0, maxGop = 64, minGop = 8, exporting = 1;
    const char* preset = "medium";
    static const char* keys[] = {"width", "height", "fps_num", "fps_den", "preset", "threads",
        "frame_threads", "wpp", "max_gop", "min_gop", "export_metadata", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "iiii|siiiiii", const_cast<char**>(keys),
        &width, &height, &fpsNum, &fpsDen, &preset, &threads, &frameThreads, &wpp, &maxGop, &minGop, &exporting))
        return nullptr;
    if (width < 32 || height < 32 || width % 32 || height % 32 || fpsNum < 1 || fpsDen < 1 ||
        threads < 1 || frameThreads < 1 || minGop < 1 || maxGop < minGop) {
        PyErr_SetString(PyExc_ValueError, "invalid encoder size, rate or thread/GOP counts");
        return nullptr;
    }
    EncoderState* s = new EncoderState;
    s->param = x265_param_alloc();
    if (!s->param || x265_param_default_preset(s->param, preset, nullptr) < 0) {
        delete s;
        PyErr_SetString(PyExc_ValueError, "invalid x265 preset");
        return nullptr;
    }
    s->param->sourceWidth = width;
    s->param->sourceHeight = height;
    s->param->fpsNum = fpsNum;
    s->param->fpsDenom = fpsDen;
    s->param->internalCsp = X265_CSP_I444;
    s->param->internalBitDepth = 8;
    s->param->vui.matrixCoeffs = 0;
    s->param->vui.bEnableVideoSignalTypePresentFlag = 1;
    s->param->vui.bEnableColorDescriptionPresentFlag = 1;
    s->param->vui.bEnableVideoFullRangeFlag = 1;
    s->param->bLossless = 1;
    s->param->bframes = 0;
    s->param->maxNumReferences = 3;
    s->param->keyframeMax = maxGop;
    s->param->keyframeMin = minGop;
    s->param->bOpenGOP = 0;
    s->param->bEnableWavefront = wpp;
    s->param->frameNumThreads = frameThreads;
    s->param->maxCUSize = 64;
    s->param->minCUSize = 8;
    s->param->logLevel = X265_LOG_ERROR;
    s->param->bAnnexB = 1;
    s->param->bRepeatHeaders = 1;
    std::string pools = std::to_string(threads);
    x265_param_parse(s->param, "pools", pools.c_str());
    Py_BEGIN_ALLOW_THREADS
    s->encoder = x265_encoder_open(s->param);
    Py_END_ALLOW_THREADS
    if (!s->encoder) {
        delete s;
        PyErr_SetString(PyExc_RuntimeError, "failed to open x265 encoder");
        return nullptr;
    }
    if (exporting) x265_codec_enable_export(s->encoder);
    x265_picture_init(s->param, &s->input);
    x265_picture_init(s->param, &s->output);
    s->planar.resize(static_cast<size_t>(width) * height * 3);
    return PyCapsule_New(s, "codec.x265", destroy);
}

static PyObject* array_copy(int nd, npy_intp* dims, int type, const void* data, size_t bytes) {
    PyObject* arr = PyArray_SimpleNew(nd, dims, type);
    if (arr) memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)), data, bytes);
    return arr;
}

static bool set(PyObject* dict, const char* key, PyObject* value) {
    if (!value) return false;
    int ret = PyDict_SetItemString(dict, key, value);
    Py_DECREF(value);
    return ret == 0;
}

static PyObject* encode(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject* capsule;
    PyObject* pixels = Py_None;
    int frameIdx = 0, exportNal = 0;
    static const char* keys[] = {"encoder", "pixels", "frame_idx", "export_nal", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|Oii", const_cast<char**>(keys),
                                    &capsule, &pixels, &frameIdx, &exportNal)) return nullptr;
    EncoderState* s = state(capsule);
    if (!s) return nullptr;
    if (s->drained && pixels != Py_None) {
        PyErr_SetString(PyExc_ValueError, "cannot feed a drained encoder");
        return nullptr;
    }
    x265_picture* input = nullptr;
    if (pixels != Py_None) {
        if (!PyArray_Check(pixels)) {
            PyErr_SetString(PyExc_TypeError, "pixels must be a contiguous uint8 BGR array");
            return nullptr;
        }
        PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(pixels);
        int width = s->param->sourceWidth, height = s->param->sourceHeight;
        if (PyArray_TYPE(arr) != NPY_UINT8 || !PyArray_IS_C_CONTIGUOUS(arr) || PyArray_NDIM(arr) != 3 ||
            PyArray_DIM(arr, 0) != height || PyArray_DIM(arr, 1) != width || PyArray_DIM(arr, 2) != 3) {
            PyErr_SetString(PyExc_ValueError, "pixels must match encoder H,W,3 uint8 BGR");
            return nullptr;
        }
        size_t count = static_cast<size_t>(width) * height;
        const uint8_t* bgr = static_cast<const uint8_t*>(PyArray_DATA(arr));
        uint8_t* green = s->planar.data();
        uint8_t* blue = green + count;
        uint8_t* red = blue + count;
        Py_BEGIN_ALLOW_THREADS
        for (size_t i = 0; i < count; i++) {
            blue[i] = bgr[i * 3]; green[i] = bgr[i * 3 + 1]; red[i] = bgr[i * 3 + 2];
        }
        Py_END_ALLOW_THREADS
        s->input.planes[0] = green;
        s->input.planes[1] = blue;
        s->input.planes[2] = red;
        for (int i = 0; i < 3; i++) s->input.stride[i] = width;
        s->input.pts = frameIdx;
        input = &s->input;
    } else s->drained = true;
    x265_nal* nals = nullptr;
    uint32_t n = 0;
    int ret;
    Py_BEGIN_ALLOW_THREADS
    ret = x265_encoder_encode(s->encoder, &nals, &n, input, &s->output);
    Py_END_ALLOW_THREADS
    if (ret < 0) {
        PyErr_SetString(PyExc_RuntimeError, "x265 encode failed"); return nullptr;
    }
    if (!ret) Py_RETURN_NONE;
    size_t payload = 0;
    for (uint32_t i = 0; i < n; i++) payload += nals[i].sizeBytes;
    PyObject* item = PyDict_New();
    if (!item) return nullptr;
    const char* picture = IS_X265_TYPE_I(s->output.sliceType) ? "I" : "P";
    if (!set(item, "frame_idx", PyLong_FromLong(s->output.poc)) ||
        !set(item, "pict_type", PyUnicode_FromString(picture)) ||
        !set(item, "width", PyLong_FromLong(s->param->sourceWidth)) ||
        !set(item, "height", PyLong_FromLong(s->param->sourceHeight)) ||
        !set(item, "packet_size", PyLong_FromSize_t(payload)) ||
        !set(item, "codec_name", PyUnicode_FromString("hevc"))) { Py_DECREF(item); return nullptr; }
    if (exportNal) {
        PyObject* bytes = PyBytes_FromStringAndSize(nullptr, payload);
        if (!bytes) { Py_DECREF(item); return nullptr; }
        char* dst = PyBytes_AS_STRING(bytes);
        for (uint32_t i = 0; i < n; i++) {
            memcpy(dst, nals[i].payload, nals[i].sizeBytes); dst += nals[i].sizeBytes;
        }
        if (!set(item, "nal", bytes)) { Py_DECREF(item); return nullptr; }
    }
    CodecExportView view;
    if (x265_codec_get_export(s->encoder, &view) == 0) {
        npy_intp md[] = {(view.height + 7) / 8, (view.width + 7) / 8, 2, 4};
        npy_intp cd[] = {md[0], md[1], 5};
        npy_intp sd[] = {(view.height + 3) / 4, (view.width + 3) / 4};
        npy_intp td[] = {(view.height + view.ctuSize - 1) / view.ctuSize,
                        (view.width + view.ctuSize - 1) / view.ctuSize};
        PyObject* motion = array_copy(4, md, NPY_FLOAT32, view.motion, md[0]*md[1]*8*sizeof(float));
        if (motion) {
            float* cells = static_cast<float*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(motion)));
            float interval = static_cast<double>(s->param->fpsDenom)/s->param->fpsNum;
            for (size_t i = 0; i < static_cast<size_t>(md[0]*md[1]*2); i++) cells[i*4+2] *= interval;
        }
        PyObject* cost = PyDict_New();
        if (!cost || !set(cost, "ctu_bit_cost", array_copy(2, td, NPY_INT32, view.ctuCost, td[0]*td[1]*sizeof(int32_t))) ||
            !set(cost, "sub_mb_bit_cost", array_copy(2, sd, NPY_FLOAT32, view.subcost, sd[0]*sd[1]*sizeof(float))) ||
            !set(item, "motion", motion) || !set(item, "coding_units", array_copy(3, cd, NPY_INT32, view.coding, cd[0]*cd[1]*5*sizeof(int32_t)))) {
            Py_XDECREF(cost); Py_DECREF(item); return nullptr;
        }
        if (!set(item, "bitcost", cost)) { Py_DECREF(item); return nullptr; }
    }
    return item;
}

static PyMethodDef methods[] = {
    {"create", reinterpret_cast<PyCFunction>(create), METH_VARARGS|METH_KEYWORDS, "Create an isolated lossless RGB x265 encoder."},
    {"encode", reinterpret_cast<PyCFunction>(encode), METH_VARARGS|METH_KEYWORDS, "Feed a BGR frame or flush; export final codec metadata."},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "x265_encoder", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_x265_encoder() { import_array(); return PyModule_Create(&module); }
