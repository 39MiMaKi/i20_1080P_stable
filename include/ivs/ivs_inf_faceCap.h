#ifndef __IVS_INF_FACECAP_H__
#define __IVS_INF_FACECAP_H__

#ifdef __cplusplus
#if __cplusplus
extern "C"
{
#endif
#endif /* __cplusplus */

#include "ivs_common.h"
#define FACECAP_VERSION_NUM 0x00000202
#define FACECAP_NUM_OF_FACES 100

uint32_t facecap_get_version_info(void);

/*
 * @fn int FaceCap_CropResizeNV12(uint8_t* input, int input_height, int input_width,
                                  uint8_t* output, int output_height, int output_width,
                                  bool cvtbgra, int x1, int y1, int x2, int y2);
 *
 * 在给定的NV12图像中扣取ROI图像。
 *
 * @param[in] input         输入NV12图像首地址
 * @param[in] input_height  输入NV12图像的高
 * @param[in] input_width   输入NV12图像的宽
 * @param[out] output       输出ROI图像的首地址
 * @param[in] output_height 输出ROI图像的高
 * @param[in] output_width  输出ROI图像的宽
 * @param[in] cvtbgra       输入ROI图像的格式，true: BGRA，false: NV12
 * @param[in] x1            输入ROI在NV12图像里左上角x坐标
 * @param[in] y1            输入ROI在NV12图像里左上角y坐标
 * @param[in] x2            输入ROI在NV12图像里右下角x坐标
 * @param[in] y2            输入ROI在NV12图像里右下角y坐标
 *
 * @retval -1 失败,输入参数配置不正确
 * @retval 0 成功,
 *
 * @remark 无
 *
 * @attention output 需提预先开辟内存空间
 */
int FaceCap_CropResizeNV12(uint8_t* input, int input_height, int input_width,
                           uint8_t* output, int output_height, int output_width,
                           bool cvtbgra, int x1, int y1, int x2, int y2);
/*
 * 人脸信息角度结构体
 */
typedef struct {
    float yaw;
    float pitch;
    float roll;
}faceCap_face_pose;

/*
 * 人脸信息结构体
 */
typedef struct {
    IVSRect box; /**< 人脸完成扩充后的坐标，基于该坐标可以完成抠图操作用于人脸识别流程 */
    IVSRect show_box; /**< 人脸区域真实坐标 */
    int class_id; /**< reserved 预留接口>*/
    int track_id; /**< 人脸跟踪id>*/
    float face_quality_score; /**< 人脸质量得分>*/
    bool face_state_quality;  /**< 人脸质量状态 0：质量不满足 1：质量满足（可用于抠图、识别）>*/
    faceCap_face_pose face_pose_res; /**< reserved 预留接口**/
    float confidence; /**< 人脸检测结果的置信度 */
    float blur_score; /**< reserved 预留接口 */
    float landmark72[144]; /**< 人脸72个关键点,参考坐标原点为输入图像的(0，0)点>*/
    float relative_landmark72[144]; /**< 人脸72个关键点，参考坐标原点为(box.x,box.y),配合box用于人脸识别流程>*/
    int left_eye_status; /**< reserved 预留接口*/
    int right_eye_status; /**< reserved 预留接口*/
    float faceLivenessScore; /**< reserved 预留接口 */
}faceCap_face_info;

/*
 * 人脸检测输入结构体
 */
typedef struct facecap_param_input_t {
    int nmem_size; /**< 可配置的nmem size 单位:字节，配置0会默认分配所有nmem内存.*/
    int share_mem_mode; /**< 共享内存模式，目前支持0和4; 0: DEFAULT 方式. 4: SMART_REUSE_MEM方式,更省nmem内存.*/
    int ptime; /**< 1: 打印算法处理时间信息，用于debug; 0 :不打印处理时间.*/
    const char* detect_model_path;
    const char* attr_model_path;
    const char* blur_model_path;
    unsigned int max_face_box; /**< 人脸检测处理过程中保留的框数量 */
    int sense; /**< 灵敏度等级，分4个等级 0～3，等级越高检测越灵敏 */
    int detdist; /**< 检测距离等级，分3个等级 0～2,等级越高检测距离越远 */
    int skip_num; /**< 跳帧数目 */
    unsigned int delay; /**< 预留接口 */
    IVSFrameInfo frameInfo; /**< 帧信息 */
    bool rot90; /**< reserved 预留接口 图像是否顺时针旋转90度*/
    bool switch_liveness; /**< reserved 预留接口*/
    /*注意 进行人脸选优抓拍时要同时打开 switch_face_pose/switch_face_blur/switch_landmark 这几个开关，否则无法进行结果选优.*/
    bool switch_face_pose; /**< 人脸角度开关，true: 打开，face_quality_score，face_state_quality会输出正常结果，false: 关闭 face_quality_score=-1.0 face_state_quality=0 处于无效状态.*/
    bool switch_face_blur; /**< 人脸模糊开关，true: 打开，blur_score 会输出正常结果，false: 关闭 blur_score=-1.0 结果无效. 注意，模糊开关打开的同时要打开人脸角度开关否则无法运行.*/
    bool switch_landmark;    /* < 人脸关键点开关，true: 打开 landmark72 会输出正常结果，false:关闭，landmark72 结果无效 预留接口> */

    float threshold; /**< 人脸质量阈值，0-1.8，默认值0.85（人脸质量达到要求，得分越高，质量越高）>*/
    float blur_threshold; /**< 人脸模糊阈值，0-1，默认值0.4（人脸模糊达到要求，得分越高，质量越高）>*/
    int quality_cycle; /**< 人脸质量检测周期，以帧为单位，默认值为24>*/
    int track_lifecycle; /**< 跟踪生命周期，已跟踪目标(已存在的track_id)在lifecycle内没有检测到则不再继续跟踪，以帧为单位，默认值为20>*/
}facecap_param_input_t;

/*
 * 人脸检测输出结构体
 */
typedef struct {
    int count; /**< 识别出人脸的个数 */
    faceCap_face_info face[FACECAP_NUM_OF_FACES]; /**< 识别出的人脸信息 */
    int64_t timeStamp; /**< 时间戳 */
}facecap_param_output_t;

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif /* __cplusplus */
#endif /* __IVS_INF_FACECAP_H__ */
