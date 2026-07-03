#ifndef __FACEREC_H__
#define __FACEREC_H__

#ifdef __cplusplus
#if __cplusplus
extern "C"
{
#endif
#endif /* __cplusplus */

#define FACEREC_VERSION_NUM               0x00100004
/**
 * limit
 **/
// #define MAX_ORI_FACE_IMAGE_COUNT          9
#define MAX_FACE_IMAGE_INPUT_WIDTH        1100
#define MAX_FACE_IMAGE_INPUT_HEIGHT       1100
#define MIN_FACE_SIZE       30
#define FEATURE_SIZE                      512
#define NUM_OF_LANDMARK  144
#define MASK_MODE 0
#define EMB_SIZE (FEATURE_SIZE << MASK_MODE)

/**
 * return value
 **/
#define    FR_CORE_EINVAL                -2        /* Invalid argument */
#define    FR_CORE_ELOWQ                 -3        /* Low quality face */
#define    FR_CORE_ESKIPF                -4        /* Skip Frame*/
#define    FR_CORE_EEXIST                -5        /* Alreay exist */
#define    FR_CORE_EUPLIMIT              -6        /* Reach up limit */
#define    FR_CORE_ELOWLIMIT             -7        /* Reach low limit */
#define    FR_CORE_ECONNECT              -8        /* Connect server faild */
#define    FR_CORE_ENOEXIST              -9        /* uid is not existed*/
#define    FR_CORE_EPREPROCESS           -11       /* Preprocess  Error*/

typedef struct _face_core_rectangle_t {
    int x;
    int y;
    int width;
    int height;
}face_core_rectangle_t;

typedef struct _face_core_image_t {
    uint8_t  *buf;                                       /* image hand */
    char  imagename[200];                            /* image name */
    int ori_width;
    int ori_height;

    face_core_rectangle_t rectangle;
    int landmark[NUM_OF_LANDMARK];
    float face_quality_score;
    int cur_frame;
} face_core_image_t;

typedef struct _fr_core_input_t {
    face_core_image_t *image;            /* images */

    bool select_flag;  // false : no selection for face;  true: select the high quality face;
    float select_thresh; //params for face selection
    int select_step;   //params for face selection
} fr_core_input_t;


typedef struct _fr_core_feature_t {
    float emb[EMB_SIZE];                                 /* face recognize features */
} fr_core_feature_t;


uint32_t facerec_get_version_info(void);
/**
 *get version info from libfacerec.so
 *RETURN:
 *  the version of libfacerec.so
 **/

void* FaceRec_Init(const char* model_path);
/**
 * input: default facerec model path
 * RETURN:
 *   FaceRec handle
 **/

int FaceRec_FeatureCalc(void *handle, fr_core_input_t *input_src,fr_core_feature_t* output);
/**
 *handle: the handle returned by FaceRec_Init
 *input_src: fr_core_input_t ptr
 *output: fr_core_features_t ptr
 *RETURN:
 *0 if success, < 0 if failed
 */

void FaceRec_DeInit(void *handle);
/**
 *handle: the handle returned by FaceRec_Init
 **/

int FaceRec_ScoreCalc(void *handle,float* emb,float** base_addr,int base_size,float* score,int* index,float* min_dist,int flag,float th1,float th2,int K,float t);
/**
 *handle: the handle returned by FaceRec_Init
 *emb:  the face feature need to recgnize
 *base_addr: addr of the registed face feature library
 *score: match score
 *index: the match face index in the base
 *min_dist:     max value for face similarity
 *flag: work mode: 0 for register, 1 for recognize ,2 for backlight recognition
 *th1: param for face match : 0.128 for register, 0.12 for recognize
 *th2: param for face match : 1.0 for register, 1.05 for recognize
 *K: param for face match
 *t: param for face match
 *RETURN:   0 :  same as the "index" person in base,
            -1 : different from all person in base
 */

int FaceRec_CropResizeNv12(void *handle,uint8_t* input,int input_height,int input_width,uint8_t* output,int output_height,int output_width,bool cvtbgra,int x1,int y1,int x2,int y2);

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif /* __cplusplus */

#endif /* __FACE_CORE_H__ */
