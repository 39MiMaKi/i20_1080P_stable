#pragma once
#include "opencv2/opencv.hpp"
#include "imp/imp_isp.h"
#include <deque>
#include <numeric>

const int max_exp = 7496;
const int min_exp = 4;

const int target_brightness = 100;
const int target_brightness_global = 100;
const int SMALL_THRESHOLD = 5;  // 小阈值，您可以根据实际需要调整
const int LARGE_THRESHOLD = 20; // 大阈值，您可以根据实际需要调整

double compute_normalized_brightness(const cv::Mat frame);

template<typename T>
T clamp(const T& val, const T& min_val, const T& max_val) {
    return std::max(min_val, std::min(max_val, val));
}

class PIDController {
public:
    int current_brightness;
    PIDController(double Kp, double Ki, double Kd);

    double compute_new_exp(const cv::Mat src, const cv::Rect face, double t_now, bool night_flag);

private:
    double Kp, Ki, Kd, last_t;
    double last_error;
    std::deque<double> errors;
    bool needsAdjustment = true;  // 初始状态，表示需要调整
    int exposure_time = 1000;
    int consecutive_small_errors = 0; // 用于计数连续误差小于小阈值的帧数
    const int CONSECUTIVE_COUNT_THRESHOLD = 5; // 连续帧数的阈值，可以根据需要调整
};

double compute_normalized_brightness(const cv::Mat frame)
{
    cv::Mat gray;
    if (frame.channels() != 1)
    {
        cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    else
        gray = frame;
   
    cv::Mat pix = gray.reshape(1, gray.cols * gray.rows);
    cv::sort(pix, pix, cv::SORT_DESCENDING);
    cv::Scalar avg = cv::mean(pix.rowRange(0, (int)(pix.rows * 0.5)));
    return avg[0];
}

PIDController::PIDController(double Kp, double Ki, double Kd)
{
    this->Kp = Kp;
    this->Ki = Ki;
    this->Kd = Kd;
    this->last_t = 0;
    this->last_error = 0;
}

double PIDController::compute_new_exp(cv::Mat src, const cv::Rect face, double t_now, bool global_flag) {
    // 获取当前曝光时间
    IMPISPAEExprInfo EXP_info;
    IMP_ISP_Tuning_GetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info);
    exposure_time = EXP_info.AeIntegrationTime;

    if (last_t == 0) {
        last_t = t_now;
        return exposure_time;
    }

    if (!face.empty())
        src = src(face);

    current_brightness = compute_normalized_brightness(src);
    int error = (global_flag?target_brightness_global: target_brightness) - current_brightness;
    double dt = t_now - last_t;

    if (abs(error) > LARGE_THRESHOLD) {
        needsAdjustment = true;  // 当误差超过大阈值时，标记为需要调整
        consecutive_small_errors = 0;  // 重置连续小误差计数
    }
    else if (abs(error) < SMALL_THRESHOLD) {
        consecutive_small_errors++;  // 当误差小于小阈值时，增加连续小误差计数
        if (consecutive_small_errors >= CONSECUTIVE_COUNT_THRESHOLD) {
            needsAdjustment = false;  // 当连续误差小于小阈值的帧数超过设定阈值时，标记为不需要调整
        }
    }
    else {
        consecutive_small_errors = 0;  // 误差在大阈值和小阈值之间则重置计数
    }

    if (needsAdjustment) {
        if (errors.size() < 60)
            errors.push_back(error);
        else {
            errors.pop_front();
            errors.push_back(error);
        }

        double integral = std::accumulate(errors.begin(), errors.end(), 0.0); //I
        double derivative = (error - last_error) / dt; //D
        double output = Kp * error + Ki * integral + Kd * derivative;

        if (abs(error) > SMALL_THRESHOLD) {  // 只有当误差超过小阈值时才进行调整
            exposure_time += output;
            exposure_time = clamp(exposure_time, min_exp, max_exp);// 限制曝光时间范围
        }

        last_error = error;
        last_t = t_now;

//        std::cout << "proposed exp = " << exposure_time << " error = " << error << " bright = " << current_brightness << " P = " << Kp * error << " I = " << Ki * integral << " D = " << Kd * derivative << std::endl;
    }

    return exposure_time;
}
