"""Add final coding metadata export to x265 3.5 without changing its ABI."""
import sys
from pathlib import Path

root = Path(sys.argv[1]) / 'source'

def replace(name, old, new):
    path = root / name
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f'expected one patch site in {name}: {old[:70]}')
    path.write_text(text.replace(old, new))

replace('encoder/encoder.h', '    Frame*             m_exportedPic;', '    bool               m_codecExport;\n    Frame*             m_exportedPic;')
replace('encoder/encoder.cpp', '    m_exportedPic = NULL;\n    m_numDelayedPic', '    m_codecExport = false;\n    m_exportedPic = NULL;\n    m_numDelayedPic')
replace('common/framedata.h', '    FrameData();', '''    float* m_codecSubcost;
    int32_t* m_codecCtuCost;
    int32_t* m_codecCoding;
    float* m_codecMotion;
    double* m_codecAssigned;
    void enableCodecExport();
    FrameData();''')
replace('common/framedata.cpp', 'void FrameData::destroy()\n{', '''void FrameData::enableCodecExport()
{
    int width = (m_param->sourceWidth + 3) / 4;
    int height = (m_param->sourceHeight + 3) / 4;
    int cells = ((m_param->sourceWidth + 7) / 8) * ((m_param->sourceHeight + 7) / 8);
    int ctus = m_slice->m_sps->numCUsInFrame;
    if (!m_codecSubcost)
    {
        m_codecSubcost = X265_MALLOC(float, width * height);
        m_codecCtuCost = X265_MALLOC(int32_t, ctus);
        m_codecAssigned = X265_MALLOC(double, ctus);
        m_codecCoding = X265_MALLOC(int32_t, cells * 5);
        m_codecMotion = X265_MALLOC(float, cells * 8);
    }
    memset(m_codecSubcost, 0, width * height * sizeof(float));
    memset(m_codecCtuCost, 0, ctus * sizeof(int32_t));
    memset(m_codecAssigned, 0, ctus * sizeof(double));
    memset(m_codecCoding, -1, cells * 5 * sizeof(int32_t));
    memset(m_codecMotion, 0, cells * 8 * sizeof(float));
}

void FrameData::destroy()
{
    X265_FREE(m_codecSubcost);
    X265_FREE(m_codecCtuCost);
    X265_FREE(m_codecAssigned);
    X265_FREE(m_codecCoding);
    X265_FREE(m_codecMotion);''')
replace('encoder/frameencoder.cpp', '    m_frame = curFrame;\n', '    m_frame = curFrame;\n    if (m_top->m_codecExport)\n        curFrame->m_encData->enableCodecExport();\n')
replace('encoder/entropy.h', '    Entropy();', '''    int codecBitPosition() const;
    bool codecWriting(const CUData& cu) const;
    void codecAddCost(const CUData& cu, uint32_t part, uint32_t log2Size, double bits);
    Entropy();''')
replace('encoder/entropy.cpp', 'void Entropy::encodeCTU(const CUData& ctu, const CUGeom& cuGeom)\n{', '''int Entropy::codecBitPosition() const
{
    return m_bitIf->getNumberOfWrittenBits() + m_numBufferedBytes * 8 + 23 + m_bitsLeft;
}

bool Entropy::codecWriting(const CUData& cu) const
{
    return m_bitIf && cu.m_encData->m_codecSubcost;
}

void Entropy::codecAddCost(const CUData& cu, uint32_t part, uint32_t log2Size, double bits)
{
    if (!bits)
        return;
    int x = cu.m_cuPelX + g_zscanToPelX[part];
    int y = cu.m_cuPelY + g_zscanToPelY[part];
    int width = cu.m_encData->m_param->sourceWidth;
    int height = cu.m_encData->m_param->sourceHeight;
    int x1 = X265_MIN(x + (1 << log2Size), width);
    int y1 = X265_MIN(y + (1 << log2Size), height);
    int stride = (width + 3) / 4;
    int cells = ((x1 + 3) / 4 - x / 4) * ((y1 + 3) / 4 - y / 4);
    if (cells <= 0)
        return;
    float add = bits / cells;
    for (int gy = y / 4; gy < (y1 + 3) / 4; gy++)
        for (int gx = x / 4; gx < (x1 + 3) / 4; gx++)
            cu.m_encData->m_codecSubcost[gy * stride + gx] += add;
    cu.m_encData->m_codecAssigned[cu.m_cuAddr] += bits;
}

class CodecCostScope
{
    Entropy& coder;
    const CUData& cu;
    uint32_t part, log2Size;
    int before;
    double assigned;
    bool enabled;
public:
    CodecCostScope(Entropy& e, const CUData& c, uint32_t p, uint32_t size)
        : coder(e), cu(c), part(p), log2Size(size), enabled(e.codecWriting(c))
    {
        if (enabled)
        {
            before = coder.codecBitPosition();
            assigned = cu.m_encData->m_codecAssigned[cu.m_cuAddr];
        }
    }
    ~CodecCostScope()
    {
        if (enabled)
        {
            double nested = cu.m_encData->m_codecAssigned[cu.m_cuAddr] - assigned;
            coder.codecAddCost(cu, part, log2Size, X265_MAX(0.0, coder.codecBitPosition() - before - nested));
        }
    }
};

void Entropy::encodeCTU(const CUData& ctu, const CUGeom& cuGeom)
{
    bool exporting = codecWriting(ctu);
    int before = exporting ? codecBitPosition() : 0;
    if (exporting)
        ctu.m_encData->m_codecAssigned[ctu.m_cuAddr] = 0;''')
replace('encoder/entropy.cpp', '    encodeCU(ctu, cuGeom, 0, 0, bEncodeDQP);\n}', '''    encodeCU(ctu, cuGeom, 0, 0, bEncodeDQP);
    if (exporting)
    {
        int bits = X265_MAX(0, codecBitPosition() - before);
        ctu.m_encData->m_codecCtuCost[ctu.m_cuAddr] = bits;
        double assigned = ctu.m_encData->m_codecAssigned[ctu.m_cuAddr];
        codecAddCost(ctu, 0, ctu.m_encData->m_param->maxLog2CUSize, bits - assigned);
    }
}''')
replace('encoder/entropy.cpp', '    const Slice* slice = ctu.m_slice;\n\n    int cuSplitFlag', '    CodecCostScope cost(*this, ctu, absPartIdx, cuGeom.log2CUSize);\n    const Slice* slice = ctu.m_slice;\n\n    int cuSplitFlag')
replace('encoder/entropy.cpp', '    uint32_t trSize = 1 << log2TrSize;\n    uint32_t tqBypass', '    CodecCostScope cost(*this, cu, absPartIdx, log2TrSize + (ttype == TEXT_LUMA ? 0 : cu.m_hChromaShift));\n    uint32_t trSize = 1 << log2TrSize;\n    uint32_t tqBypass')
api = (Path(__file__).parent / 'codec_export_api.cpp').read_text()
with (root / 'encoder/api.cpp').open('a') as stream:
    stream.write('\n' + api)

(root / 'encoder/codec_export.h').write_text((Path(__file__).parent / 'codec_export.h').read_text())
