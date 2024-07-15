#pragma once
#include "opencv2/opencv.hpp"
#include <deque>
#include <numeric>

const int max_exp = 7496;
const int min_exp = 4;

const int target_brightness = 100;
const int target_brightness_global = 40;
const int SMALL_THRESHOLD = 5;  // С��ֵ�������Ը���ʵ����Ҫ����
const int LARGE_THRESHOLD = 20; // ����ֵ�������Ը���ʵ����Ҫ����

double compute_normalized_brightness(const cv::Mat frame);

template<typename T>
T clamp(const T& val, const T& min_val, const T& max_val) {
    return std::max(min_val, std::min(max_val, val));
}

class PIDController {
public:
    PIDController(double Kp, double Ki, double Kd);

    double compute_new_exp(const cv::Mat src, const cv::Rect face, double t_now, bool night_flag);

private:
    double Kp, Ki, Kd, last_t;
    double last_error;
    std::deque<double> errors;
    bool needsAdjustment = true;  // ��ʼ״̬����ʾ��Ҫ����
    int exposure_time = max_exp; //������ƽ� ��ʵ����Ҫ
    int consecutive_small_errors = 0; // ���ڼ����������С��С��ֵ��֡��
    const int CONSECUTIVE_COUNT_THRESHOLD = 5; // ����֡������ֵ�����Ը�����Ҫ����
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
    if (last_t == 0) {
        last_t = t_now;
        return exposure_time;
    }

    if (!face.empty())
        src = src(face);

    int current_brightness = compute_normalized_brightness(src);
    int error = (global_flag?target_brightness_global: target_brightness) - current_brightness;
    double dt = t_now - last_t;

    if (abs(error) > LARGE_THRESHOLD) {
        needsAdjustment = true;  // ����������ֵʱ�����Ϊ��Ҫ����
        consecutive_small_errors = 0;  // ��������С������
    }
    else if (abs(error) < SMALL_THRESHOLD) {
        consecutive_small_errors++;  // �����С��С��ֵʱ����������С������
        if (consecutive_small_errors >= CONSECUTIVE_COUNT_THRESHOLD) {
            needsAdjustment = false;  // ���������С��С��ֵ��֡�������趨��ֵʱ�����Ϊ����Ҫ����
        }
    }
    else {
        consecutive_small_errors = 0;  // ����ڴ���ֵ��С��ֵ֮�������ü���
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

        if (abs(error) > SMALL_THRESHOLD) {  // ֻ�е�����С��ֵʱ�Ž��е���
            exposure_time += output;
            exposure_time = clamp(exposure_time, min_exp, max_exp);// �����ع�ʱ�䷶Χ
        }

        last_error = error;
        last_t = t_now;

//        std::cout << "proposed exp = " << exposure_time << " error = " << error << " bright = " << current_brightness << " P = " << Kp * error << " I = " << Ki * integral << " D = " << Kd * derivative << std::endl;
    }

    return exposure_time;
}
