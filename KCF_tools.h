//
// Created by rfv56 on 2024/7/4.
//

#ifndef KCF_KCF_TOOLS_H
#define KCF_KCF_TOOLS_H

#include <opencv2/opencv.hpp>

namespace RectTools {

    template<typename t>
    inline cv::Vec<t, 2> center(const cv::Rect_<t> &rect) {
        return cv::Vec<t, 2>(rect.x + rect.width / (t) 2, rect.y + rect.height / (t) 2);
    }

    template<typename t>
    inline t x2(const cv::Rect_<t> &rect) {
        return rect.x + rect.width;
    }

    template<typename t>
    inline t y2(const cv::Rect_<t> &rect) {
        return rect.y + rect.height;
    }

    template<typename t>
    inline void resize(cv::Rect_<t> &rect, float scalex, float scaley = 0) {
        if (!scaley)scaley = scalex;
        rect.x -= rect.width * (scalex - 1.f) / 2.f;
        rect.width *= scalex;

        rect.y -= rect.height * (scaley - 1.f) / 2.f;
        rect.height *= scaley;

    }

    template<typename t>
    inline void limit(cv::Rect_<t> &rect, cv::Rect_<t> limit) {
        if (rect.x + rect.width > limit.x + limit.width)rect.width = (limit.x + limit.width - rect.x);
        if (rect.y + rect.height > limit.y + limit.height)rect.height = (limit.y + limit.height - rect.y);
        if (rect.x < limit.x) {
            rect.width -= (limit.x - rect.x);
            rect.x = limit.x;
        }
        if (rect.y < limit.y) {
            rect.height -= (limit.y - rect.y);
            rect.y = limit.y;
        }
        if (rect.width < 0)rect.width = 0;
        if (rect.height < 0)rect.height = 0;
    }

    template<typename t>
    inline void limit(cv::Rect_<t> &rect, t width, t height, t x = 0, t y = 0) {
        limit(rect, cv::Rect_<t>(x, y, width, height));
    }

    template<typename t>
    inline cv::Rect getBorder(const cv::Rect_<t> &original, cv::Rect_<t> &limited) {
        cv::Rect_<t> res;
        res.x = limited.x - original.x;
        res.y = limited.y - original.y;
        res.width = x2(original) - x2(limited);
        res.height = y2(original) - y2(limited);
        assert(res.x >= 0 && res.y >= 0 && res.width >= 0 && res.height >= 0);
        return res;
    }

    inline cv::Mat subwindow(const cv::Mat &in, const cv::Rect &window, int borderType = cv::BORDER_CONSTANT) {
        cv::Rect cutWindow = window;
        RectTools::limit(cutWindow, in.cols, in.rows);
        if (cutWindow.height <= 0 || cutWindow.width <= 0)
            assert(0); //return cv::Mat(window.height,window.width,in.type(),0) ;
        cv::Rect border = RectTools::getBorder(window, cutWindow);
        cv::Mat res = in(cutWindow);

        if (border != cv::Rect(0, 0, 0, 0)) {
            cv::copyMakeBorder(res, res, border.y, border.height, border.x, border.width, borderType);
        }
        return res;
    }

    inline cv::Mat getGrayImage(cv::Mat img) {
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
        img.convertTo(img, CV_32F, 1 / 255.f);
        return img;
    }

}


namespace FFTTools {
// Previous declarations, to avoid warnings
    inline cv::Mat fftd(cv::Mat img, bool backwards = false) {
        if (img.channels() == 1) {
            cv::Mat planes[] = {cv::Mat_<float>(img), cv::Mat_<float>::zeros(img.size())};
            cv::merge(planes, 2, img);
        }
        cv::dft(img, img, backwards ? (cv::DFT_INVERSE | cv::DFT_SCALE) : 0);

        return img;
    }

    inline cv::Mat real(cv::Mat img) {
        std::vector<cv::Mat> planes;
        cv::split(img, planes);
        return planes[0];
    }

    inline cv::Mat imag(cv::Mat img) {
        std::vector<cv::Mat> planes;
        cv::split(img, planes);
        return planes[1];
    }

    inline cv::Mat magnitude(cv::Mat img) {
        cv::Mat res;
        std::vector<cv::Mat> planes;
        cv::split(img, planes); // planes[0] = Re(DFT(I), planes[1] = Im(DFT(I))
        if (planes.size() == 1) res = cv::abs(img);
        else if (planes.size() == 2) cv::magnitude(planes[0], planes[1], res); // planes[0] = magnitude
        else
            assert(0);
        return res;
    }

    inline cv::Mat complexMultiplication(cv::Mat a, cv::Mat b) {
        std::vector<cv::Mat> pa;
        std::vector<cv::Mat> pb;
        cv::split(a, pa);
        cv::split(b, pb);

        std::vector<cv::Mat> pres;
        pres.push_back(pa[0].mul(pb[0]) - pa[1].mul(pb[1]));
        pres.push_back(pa[0].mul(pb[1]) + pa[1].mul(pb[0]));

        cv::Mat res;
        cv::merge(pres, res);

        return res;
    }

    inline cv::Mat complexDivision(cv::Mat a, cv::Mat b) {
        std::vector<cv::Mat> pa;
        std::vector<cv::Mat> pb;
        cv::split(a, pa);
        cv::split(b, pb);

        cv::Mat divisor = 1. / (pb[0].mul(pb[0]) + pb[1].mul(pb[1]));

        std::vector<cv::Mat> pres;

        pres.push_back((pa[0].mul(pb[0]) + pa[1].mul(pb[1])).mul(divisor));
        pres.push_back((pa[1].mul(pb[0]) + pa[0].mul(pb[1])).mul(divisor));

        cv::Mat res;
        cv::merge(pres, res);
        return res;
    }

    inline void rearrange(cv::Mat &img) {
        // img = img(cv::Rect(0, 0, img.cols & -2, img.rows & -2));
        int cx = img.cols / 2;
        int cy = img.rows / 2;

        cv::Mat q0(img, cv::Rect(0, 0, cx, cy)); // Top-Left - Create a ROI per quadrant
        cv::Mat q1(img, cv::Rect(cx, 0, cx, cy)); // Top-Right
        cv::Mat q2(img, cv::Rect(0, cy, cx, cy)); // Bottom-Left
        cv::Mat q3(img, cv::Rect(cx, cy, cx, cy)); // Bottom-Right

        cv::Mat tmp; // swap quadrants (Top-Left with Bottom-Right)
        q0.copyTo(tmp);
        q3.copyTo(q0);
        tmp.copyTo(q3);
        q1.copyTo(tmp); // swap quadrant (Top-Right with Bottom-Left)
        q2.copyTo(q1);
        tmp.copyTo(q2);
    }

    inline void normalizedLogTransform(cv::Mat &img) {
        img = cv::abs(img);
        img += cv::Scalar::all(1);
        cv::log(img, img);
        // cv::normalize(img, img, 0, 1, CV_MINMAX);
    }

}

#endif //KCF_KCF_TOOLS_H
