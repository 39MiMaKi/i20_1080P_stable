#include "face.h"

face::face(cv::Size frame_size, std::string path)
{
    // face detection
    float facedetect_scale = 0.5; // 0.3, 0.5, 1
    facedetect_sz = cv::Size((int)(frame_size.width * facedetect_scale), (int)(frame_size.height * facedetect_scale));
    //facedetect_sz = cv::Size(80, 45);
    net = cv::dnn::readNet(path); // load model
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    
    init(facedetect_sz, frame_size); // initailize
}

void face::init(const cv::Size input_shape, const cv::Size output_shape)
{
    // initialize
    in_w = input_shape.width;
    in_h = input_shape.height;
    out_w = output_shape.width;
    out_h = output_shape.height;

    cv::Size feature_map_2nd = { int(int((in_w + 1) / 2) / 2), int(int((in_h + 1) / 2) / 2) };
    cv::Size feature_map_3rd = { int(feature_map_2nd.width / 2), int(feature_map_2nd.height / 2) };
    cv::Size feature_map_4th = { int(feature_map_3rd.width / 2), int(feature_map_3rd.height / 2) };
    cv::Size feature_map_5th = { int(feature_map_4th.width / 2), int(feature_map_4th.height / 2) };
    cv::Size feature_map_6th = { int(feature_map_5th.width / 2), int(feature_map_5th.height / 2) };

    //feature_map_sizes.push_back(feature_map_2nd);
    feature_map_sizes.push_back(feature_map_3rd);
    feature_map_sizes.push_back(feature_map_4th);
    feature_map_sizes.push_back(feature_map_5th);
    feature_map_sizes.push_back(feature_map_6th);

    priors = generate_priors();
}

face::~face() {}

std::vector<cv::Rect2f> face::generate_priors()
{
    std::vector<cv::Rect2f> anchors;
    int feature_map_sizes_num = feature_map_sizes.size();
    for (auto i = 0; i < feature_map_sizes_num; ++i)
    {
        cv::Size feature_map_size = feature_map_sizes[i];
        std::vector<float> min_size = min_sizes[i];

        for (auto _h = 0; _h < feature_map_size.height; ++_h)
        {
            for (auto _w = 0; _w < feature_map_size.width; ++_w)
            {
                int min_size_num = min_size.size();
                for (auto j = 0; j < min_size_num; ++j)
                {
                    float s_kx = min_size[j] / in_w;
                    float s_ky = min_size[j] / in_h;

                    float cx = (_w + 0.5) * steps[i] / in_w;
                    float cy = (_h + 0.5) * steps[i] / in_h;

                    cv::Rect2f anchor = { cx, cy, s_kx, s_ky };
                    anchors.push_back(anchor);
                }
            }
        }
    }

    return anchors;
}

face_info face::decode(const cv::Mat loc, const cv::Mat conf, const float ignore_score)
{
    double max_score = -1; int max_idx = -1;
    cv::minMaxIdx(conf.col(1), NULL, &max_score, NULL, &max_idx);
    max_idx = max_score < ignore_score ? -1 : max_idx; // check score
    
    //cv::Mat sort_idx;
    //cv::sortIdx(conf.col(0), sort_idx, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);
    //std::cout << sort_idx.rowRange(0,5) << std::endl;

    face_info fb;
    if (max_idx != -1)
    {
        // get bounding box
        float cx = (priors[max_idx].x + loc.at<float>(max_idx, 0) * variance[0] * priors[max_idx].width) * out_w;
        float cy = (priors[max_idx].y + loc.at<float>(max_idx, 1) * variance[0] * priors[max_idx].height) * out_h;
        float w = priors[max_idx].width * exp(loc.at<float>(max_idx, 2) * variance[0]) * out_w;
        float h = priors[max_idx].height * exp(loc.at<float>(max_idx, 3) * variance[1]) * out_h;

        float x_re = (priors[max_idx].x + loc.at<float>(max_idx, 4) * variance[0] * priors[max_idx].width) * out_w;
        float y_re = (priors[max_idx].y + loc.at<float>(max_idx, 5) * variance[0] * priors[max_idx].height) * out_h;
        float x_le = (priors[max_idx].x + loc.at<float>(max_idx, 6) * variance[0] * priors[max_idx].width) * out_w;
        float y_le = (priors[max_idx].y + loc.at<float>(max_idx, 7) * variance[0] * priors[max_idx].height) * out_h;

        fb.faceroi = cv::Rect(cx - w / 2, cy - h / 2, w, h);
        fb.righteye = cv::Point2i((int)x_re, (int)y_re);
        fb.lefteye = cv::Point2i((int)x_le, (int)y_le);
        fb.score = (float)max_score;
    }

    return fb;
}

/* detect face */
face_info face::detect(const cv::Mat rgb)
{
    // hyperparameters
    float conf_thresh = 0.5;

    // build blob
    std::vector<cv::Mat> dnn_blobs;
    cv::Mat blob = cv::dnn::blobFromImage(rgb, 1., facedetect_sz, cv::Scalar(), false, false, CV_32F);

    // forward
    net.setInput(blob);
    net.forward(dnn_blobs, std::vector<cv::String>{ "loc", "conf", "iou"});

    /*
    cv::Mat score;
    cv::multiply(dnn_blobs[1].col(1), dnn_blobs[2], score);
    cv::sqrt(score, score);
    */

    // decode bboxes, landmarks and scores
    face_info fb = decode(dnn_blobs[0], dnn_blobs[1], conf_thresh);

    return fb;
}
