#pragma once

/*std*/
#include <poll.h>
#include <fstream>
#include <iostream>
#include <syslog.h>
#include <mutex>
#include <atomic>
#include <sched.h>
#include <numeric>
#include <thread>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <math.h>
#include <cmath>
#include <sys/types.h>
#include <sys/socket.h>
#include<sys/prctl.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <omp.h>
#include <memory>
#include <vector>
#include <condition_variable>

/*opencv452*/
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/filesystem.hpp>

/*mindray*/
#include "mindray/MPMPInterface.h"
#include "log.h"

#define PPG_size 150
#define BRE_size 225

struct MindrayData {
    float breath_wave[BRE_size];
    int breath_len;

    float ppg_wave[PPG_size];
    int ppg_len;

    int heart_rate;
    int resp_rate;
};
extern "C" int RecvCb(const uint8_t *data, int len);
#define MINDRAY

/*custom*/
#include "parameter.h"//这个放在core.h文件中更合适
#include "plug_in.h"
#include "pulse.h"
#include "breath.h"
#include "lock_free_queue.h"
#include "my_AE.h"
//#include "socket_server.h"
#include "socket_client.h"
#include "Communication_protocol.h"
#include "mindray_adapter.h"
#include "AlgoOverrideCfgData.h"
#include "data_logger.h"
#include "file_manager.h"
#include "utils.h"
#include "faceDet.h"
#include "include/core/mxu_core.hpp"



#define APP //run as APP
// #define LOG //run logger



IBABY_AlgoOverrideCfgData AlgoOverrideCfg;
cv::Mat template_img;
float alpha = 0.2f;
int frame_width = 240, frame_height = 135;
int topK = 300;
int thrv1 = 8;
int thrv2 = -2e-5;
int thrv3 = 2;
float motion_thr = 0.003;
std::vector<float> Q;
std::vector<int> L;
int face_count = 0;
int no_face_count = 0;
int in_bed_state = 3;
static bool alarm_triggered = false;
static int alarm_frame_count = 0;
float qual;
int l;
int previous_l = -1;
bool person_flug = false;


cv::Size raw_size(1920, 1080);
cv::Size npu_size = raw_size / 2;
cv::Size algorithm_size(raw_size.width / 20, raw_size.height / 20);
cv::Size algorithm_size_full(raw_size.width / 8, raw_size.height / 8);
cv::Rect algorithm_imageRect(0, 0, algorithm_size.width, algorithm_size.height);
cv::Rect raw_imageRect(0, 0, raw_size.width, raw_size.height);

cv::Scalar lower_yuv = cv::Scalar(0, 77, 133);
cv::Scalar upper_yuv = cv::Scalar(255, 127, 173);
const uint fps = 15;
const uint vote_size = fps * 10;
const int grp_num = 0;
const int chn_for_npu = 2;

static float real_fps_read_raw = 0.0f;
static float real_fps_pre_proc = 0.0f;
static float real_fps_NPU = 0.0f;
static float real_fps_algorithm = 0.0f;
static float real_fps_exposure = 0.0f;

const float activity_threshold = 3.0f; // 活动阈值

// 胸框配置参数（默认值：4倍大小，居中）
static float g_chest_width_scale = 4.0f;   // 胸框宽度倍数
static float g_chest_height_scale = 4.0f;  // 胸框高度倍数
static int g_chest_position = 0;           // 胸框位置 (0:居中, 1:下方, 2:右方, 3:上方, 4:左方)

std::mutex g_non_live_mutex;
std::pair<int, LiveStatus> g_non_live_flag = {-1, LiveStatus::LIVE};

// ROI设置全局变量（线程安全）
std::mutex g_roi_settings_mutex;
bool g_roi_enabled = false;
IBABY_Rect g_roi_frame_normalized = {0.0f, 0.0f, 0.0f, 0.0f};  // 归一化坐标

// Face/Body 设置全局变量（线程安全，存归一化坐标）
bool g_face_enabled = false;
IBABY_Rect g_face_frame_normalized = {0.0f, 0.0f, 0.0f, 0.0f};
short g_face_angle = 0;

bool g_body_enabled = false;
IBABY_Rect g_body_frame_normalized = {0.0f, 0.0f, 0.0f, 0.0f};

// 视频分辨率（默认 2: 1080p）
unsigned short g_video_resolution = 3;

/*This structure is used to transfer data between read_raw and pre_proc threads*/
struct Data_of_raw {
    cv::Mat im_raw;
    float raw_FPS;
    int frame_idx;

    // Constructor
    Data_of_raw() : im_raw(), raw_FPS(0.0f), frame_idx(0) {}

    // Method to clone the data (for deep copy)
    Data_of_raw clone() const {
        Data_of_raw copy;
        copy.im_raw = this->im_raw.clone();  // Deep copy of cv::Mat
        copy.raw_FPS = this->raw_FPS;
        copy.frame_idx = this->frame_idx;
        return copy;
    }
};

//lock_free_queue<Data_of_raw> video_buf_raw;//read to preproc

/*This structure is used to transfer data between pre_proc and algorithm threads*/
struct Data_of_bgr {
    cv::Mat im_face;
    cv::Mat im_chest;
    cv::Mat im;
    float raw_FPS;
    int frame_idx;
    cv::Rect face;
    cv::Rect chest;
    float votescore;
    int exposure_time;

    // 默认构造函数
    Data_of_bgr()
            : im_face(), im_chest(), im(), raw_FPS(0.0f), frame_idx(0), face(), chest(), votescore(0.0f),
              exposure_time(0) {}

    // 深拷贝方法
    Data_of_bgr clone() const {
        Data_of_bgr copy;
        copy.im_face = this->im_face.clone();  // 深拷贝 cv::Mat
        copy.im_chest = this->im_chest.clone();  // 深拷贝 cv::Mat
        copy.im = this->im.clone();  // 深拷贝 cv::Mat
        copy.raw_FPS = this->raw_FPS;
        copy.frame_idx = this->frame_idx;
        copy.face = this->face;  // 深拷贝 cv::Rect
        copy.chest = this->chest;  // 深拷贝 cv::Rect
        copy.votescore = this->votescore;
        copy.exposure_time = this->exposure_time;
        return copy;
    }
};

lock_free_queue<Data_of_bgr> video_buf_bgr;//preproc to algorithm

/*This structure is used to transfer data between NPU and algorithm threads*/
struct Data_of_NPU {
    cv::Rect face_ROI;
    cv::Rect chest_ROI;
    float vote_result;
    int face_id;
    cv::Point2f scores;
    bool sleep_flag; // 新增的 bool 类型成员
    int frame_idx;   // 新增的 int 类型成员

    // 默认构造函数
    Data_of_NPU()
            : face_ROI(0, 0, 0, 0), chest_ROI(0, 0, 0, 0), vote_result(0.0f),
              face_id(0), scores(0.0f, 0.0f), sleep_flag(true),
              frame_idx(0) // 初始化 frame_idx
    {}

    // 参数化构造函数
    Data_of_NPU(const cv::Rect &face, const cv::Rect &chest, float vote, int id = 0,
                cv::Point2f score_values = cv::Point2f(0.0f, 0.0f), bool active = false,
                int frame_index = 0)
            : face_ROI(face), chest_ROI(chest), vote_result(vote),
              face_id(id), scores(score_values), sleep_flag(active),
              frame_idx(frame_index) // 初始化 frame_idx
    {}
};

// 创建 NPU_data 对象时
Data_of_NPU NPU_data(cv::Rect(0, 0, 0, 0), cv::Rect(0, 0, 0, 0), 0.0f, 0, cv::Point2f(0.0f, 0.0f), false, 0);

std::mutex npu_data_mutex;
std::mutex npu_raw_mutex;

alignas(std::atomic<bool>)
std::atomic<bool> run_flag(false); // 确保内存对齐
alignas(std::atomic<bool>)
std::atomic<bool> night_flag(false); // 确保内存对齐
alignas(std::atomic<bool>)
std::atomic<bool> algorithm_init_done_flag(false); // 确保内存对齐
alignas(std::atomic<bool>)
std::atomic<bool> det_angle_flag(true); // 确保内存对齐


/*socket*/
//socket_server server(PORT_of_video);

/*send to pc*/
Data_of_video data_to_pc;

/*vote*/
int previous_sleep_score = 0;
int current_sleep_score = 0;
class VoteSystem {
private:
    float currentVote = 0.0f;

public:
    void updateVote(const cv::Point2f &point, const float activity) {
        // 根据点的x和y值更新投票
        if ((point.x > point.y) && activity < 3.0f) {
            currentVote = std::max(currentVote - 0.01f, -0.08f);
        } else if (point.x < point.y && activity > 3.0f) {
            currentVote = std::min(currentVote + 0.01f, 0.08f);
        } // 如果x=y，则不做任何事情（即增加0）
    }

    void updateAct(const float activity) {
        // 根据点的x和y值更新投票
        if (activity < 5.0f) {
            currentVote = std::max(currentVote - 0.01f, -0.15f);
        } else {
            currentVote = std::min(currentVote + 0.01f, 0.15f);
        }
    }

    float getCurrentVote() const {
        return currentVote;
    }
};

class LiveDetector {
private:
    float currentVote = 0.0f;

public:
    void updateVote(const float motion, const float smoothed_ratio) {
        if (motion < 1 && smoothed_ratio < 0.05) {
//            std::cout << "subtract -----------------------" << std::endl;
            currentVote = std::max(currentVote - 0.02f, -5.0f);
        } else {
//            std::cout << "smoothed_ratio     " << smoothed_ratio << std::endl;
            currentVote = std::min(currentVote + 0.01f, 2.0f);
        }
    }

    float getCurrentVote() const {
        return currentVote;
    }

    void resetVote() {
        currentVote = 0.0f;
    }

};

/*APP plugin*/
uint32_t connid;
PluginInfo *plugin;

void OnP2pWriteBreathe(uint8_t *data, int len);

#ifdef MINDRAY

extern std::atomic<MindrayData*> mindray_read_buf;
extern std::atomic<MindrayData*> mindray_write_buf;

#endif

void NotifyOverFile(std::vector <std::string> tmp);

void OnP2pReadBreathe(uint32_t conid, uint8_t *data, int len) {
    connid = conid;
}

/*平滑*/
class DataProcessor {
public:
    DataProcessor(size_t buffer_length) : buffer_length(buffer_length) {}

    void addDataPoint(int data_point) {
        data_buffer.push_back(data_point);
        if (data_buffer.size() > buffer_length) {
            data_buffer.pop_front();
        }
    }

    double calculateAverage() const {
        // 计算非零元素的总和
        double sum = std::accumulate(data_buffer.begin(), data_buffer.end(), 0.0,
                                     [](double a, int b) { return b != 0 ? a + b : a; });

        // 计算非零元素的数量
        int non_zero_count = std::count_if(data_buffer.begin(), data_buffer.end(), [](int i) { return i != 0; });

        // 计算非零元素的平均值，避免除以零
        return non_zero_count > 0 ? sum / non_zero_count : 0;
    }

private:
    std::deque<int> data_buffer;
    size_t buffer_length;
};

// 将RAW数据转换为BGR图像
inline void raw2bgr(cv::Mat src, int roi_rows, int roi_cols, int img_cols, uchar *dst) {
    for (int y = 0, i = 0; y < (roi_rows >> 1); y++) {
        uchar *S = src.data + ((img_cols * y) << 1);
        uchar *nextS = S + img_cols;
        for (int x = 0; x < (roi_cols >> 1); x++) {
            int index = x << 1;
            uchar r = nextS[index + 1];
            uchar g1 = S[index + 1];
            uchar g2 = nextS[index];
            uchar b = S[index];
            uchar g = cv::saturate_cast<uchar>((g1 + g2) >> 1);
            *(dst++) = r; // R
            *(dst++) = g; // G
            *(dst++) = b; // B
        }
    }
}


//inline void raw2bgr(cv::Mat src, int rows, int cols, uchar *dst) {
//    mxu::Mat mxu_src(src);
//    for (int y = 0, i = 0; y < (rows >> 1); y++) {
//        uchar *S = mxu_src.data + ((cols * y) << 1);
//        uchar *nextS = S + cols;
//        for (int x = 0; x < (cols >> 1); x++) {
//            int index = x << 1;
//            uchar r = nextS[index + 1];
//            uchar g1 = S[index + 1];
//            uchar g2 = nextS[index];
//            uchar b = S[index];
//            uchar g = mxu::saturate_cast<uchar>((g1 + g2) >> 1);
//            *(dst++) = r; // R
//            *(dst++) = g; // G
//            *(dst++) = b; // B
//        }
//    }
//    src = mxu_src.toCvMat();
//}

// 将RAW数据转换为灰度图像
inline void raw2gray(cv::Mat src, int rows, int cols, uchar *dst) {
    for (int y = 0; y < (rows >> 1); y++) {
        uchar *S = src.data + ((cols * y) << 1);
        uchar *nextS = S + cols;
        for (int x = 0; x < (cols >> 1); x++) {
            int index = x << 1;
            uchar r = nextS[index + 1]; // R
            uchar g1 = S[index + 1];    // G1
            uchar g2 = nextS[index];    // G2
            uchar b = S[index];         // B
            uchar gray = cv::saturate_cast<uchar>((r + g1 + g2 + b) >> 2); // RGGB平均
            *(dst++) = gray;
        }
    }
}

inline void raw2gray(cv::Mat src, int rows, int cols, cv::Rect face_rect, uchar *dst) {
    // 缩小 face_rect，用于与每个灰度像素位置匹配（因为每个灰度像素来自 2x2 block）
    cv::Rect face_rect_half(
            face_rect.x >> 1,
            face_rect.y >> 1,
            face_rect.width >> 1,
            face_rect.height >> 1
    );

    for (int y = 0; y < (rows >> 1); y++) {
        uchar *S = src.data + ((cols * y) << 1); // 当前行（B G）
        uchar *nextS = S + cols;                // 下一行（G R）

        for (int x = 0; x < (cols >> 1); x++) {
            int index = x << 1; // 2x2 block 左上角索引

            // 检查是否在 face_rect 区域内
            if (face_rect_half.contains(cv::Point(x, y))) {
                *(dst++) = 0; // face 区域设为 0
                continue;
            }

            uchar r = nextS[index + 1]; // R
            uchar g1 = S[index + 1];    // G1
            uchar g2 = nextS[index];    // G2
            uchar b = S[index];         // B
            uchar gray = cv::saturate_cast<uchar>((r + g1 + g2 + b) >> 2); // RGGB平均
            *(dst++) = gray;
        }
    }
}
inline void raw2gray(cv::Mat src, int rows, int cols, int border, uchar *dst) {
    for (int y = 0; y < (rows >> 1); y++) {
        uchar *S = src.data + ((cols * y) << 1);
        uchar *nextS = S + cols;
        for (int x = 0; x < (cols >> 1); x++) {
            if (x < border || x >= (cols >> 1) - border || y < border || y >= (rows >> 1) - border) {
                int index = x << 1;
                *(dst++) = nextS[index + 1]; // R
                *(dst++) = S[index + 1];    // G1
                *(dst++) = nextS[index];    // G2
                *(dst++) = S[index];         // B
            }
        }
    }
}

inline void raw2gray_center(cv::Mat src, int rows, int cols, int center_width, int center_height, uchar *dst) {
    int start_x = (cols >> 1) - (center_width >> 1);
    int end_x = (cols >> 1) + (center_width >> 1);
    int start_y = (rows >> 1) - (center_height >> 1);
    int end_y = (rows >> 1) + (center_height >> 1);

    for (int y = 0; y < (rows >> 1); y++) {
        uchar *S = src.data + ((cols * y) << 1);
        uchar *nextS = S + cols;
        for (int x = 0; x < (cols >> 1); x++) {
            if (x >= start_x && x < end_x && y >= start_y && y < end_y) {
                int index = x << 1;
                *(dst++) = nextS[index + 1]; // R
                *(dst++) = S[index + 1];    // G1
                *(dst++) = nextS[index];    // G2
                *(dst++) = S[index];         // B
            }
        }
    }
}

//inline void raw2gray(cv::Mat src, int rows, int cols, uchar *dst) {
//    mxu::Mat mxu_src(src);
//    for (int y = 0; y < (rows >> 1); y++) {
//        uchar *S = mxu_src.data + ((cols * y) << 1);
//        uchar *nextS = S + cols;
//        for (int x = 0; x < (cols >> 1); x++) {
//            int index = x << 1;
//            uchar r = nextS[index + 1]; // R
//            uchar g1 = S[index + 1];    // G1
//            uchar g2 = nextS[index];    // G2
//            uchar b = S[index];         // B
//            uchar gray = mxu::saturate_cast<uchar>((r + g1 + g2 + b) >> 2); // RGGB平均
//            *(dst++) = gray;
//        }
//    }
//    src = mxu_src.toCvMat();
//}


enum SLEEP_STATUS {
    SLEEP_UNKNOW = 0,
    SLEEP_AWAKE = 2,
    SLEEP_ASLEEP = 1
};

enum LIVE_STATUS {
    LIVE_NOT_LIVE = -1,
    LIVE_UNKNOWN = 0,
    LIVE_LIVE = 1
};

enum MASK_STATUS {
    MASK_UNCOVERED = 0,
    MASK_COVERED = 1
};
