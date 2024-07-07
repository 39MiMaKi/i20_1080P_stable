#pragma once
#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>

//视频参数
#define PORT_of_video 6666

#define BGR_WIDTH 240
#define BGR_HEIGHT 135

#define PPG_size 150
#define BRE_size 225

const int bgr_length = BGR_WIDTH * BGR_HEIGHT * 3;

#pragma pack(1)
typedef struct
{
    float bpm_pp;
    float bpm_value;

    float pul_pp[PPG_size];
    float pul_value;

    float activity;

    float bre_quality;
    float pul_quality;

    float face_x;
    float face_y;
    float face_w;
    float face_h;

    float sleep_score;
    float is_on_bed;
    double timestamp;

    float fps;
    int sn;
    int bufferSize;
}IBABY_MsgBreathResp_V5;//send to APP
#pragma pack()

struct Data_of_video
{
    uchar im_bgr[bgr_length];
    double timestamp;//reserved
    float eyes_coor[4];//reserved
    int state;
    int frame_idx;

    IBABY_MsgBreathResp_V5 data_pack;

    // 构造函数
    Data_of_video()
        : timestamp(0.0), state(0), frame_idx(0)
    {
        memset(im_bgr, 0, sizeof(im_bgr));
        memset(eyes_coor, 0, sizeof(eyes_coor));
        memset(&data_pack, 0, sizeof(data_pack)); // 初始化整个data_pack结构体为0
    }
};

struct send_to_i20
{
    int exp_time;
    int fps;
    int face[4];
    bool run_monitoring;
    bool use_static_face;

    // 构造函数
    send_to_i20(int e_time = 0, int f = 0, int f0 = 0, int f1 = 0, int f2 = 0, int f3 = 0, bool run_mon = false, bool use_static = false)
        : exp_time(e_time), fps(f), run_monitoring(run_mon), use_static_face(use_static) {
        face[0] = f0;
        face[1] = f1;
        face[2] = f2;
        face[3] = f3;
    }
};



