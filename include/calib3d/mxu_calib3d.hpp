#ifndef __JZ_MXU_CALIB3D_HPP__
#define __JZ_MXU_CALIB3D_HPP__

#include "../core/mxu_core.hpp"
#include "../features2d/mxu_features2d.hpp"

#ifdef __cplusplus
extern "C" {
#endif

/****************************************************************************************\
*                      Camera Calibration, Pose Estimation and Stereo                    *
\****************************************************************************************/
    
typedef struct MxuPOSITObject MxuPOSITObject;
           
/* Allocates and initializes MxuPOSITObject structure before doing mxuPOSIT */
MXUAPI(MxuPOSITObject*)  mxuCreatePOSITObject( MxuPoint3D32f* points, int point_count );


/* Runs POSIT (POSe from ITeration) algorithm for determining 3d position of
   an object given its model and projection in a weak-perspective case */
MXUAPI(void)  mxuPOSIT(  MxuPOSITObject* posit_object, MxuPoint2D32f* image_points,
                       double focal_length, MxuTermCriteria criteria,
                       float* rotation_matrix, float* translation_vector);
    
/* Releases MxuPOSITObject structure */
MXUAPI(void)  mxuReleasePOSITObject( MxuPOSITObject**  posit_object );

/* updates the number of RANSAC iterations */
MXUAPI(int) mxuRANSACUpdateNumIters( double p, double err_prob,
                                   int model_points, int max_iters );
    
MXUAPI(void) mxuConvertPointsHomogeneous( const MxuMat* src, MxuMat* dst );

/* Calculates fundamental matrix given a set of corresponding points */
#define MXU_FM_7POINT 1
#define MXU_FM_8POINT 2

#define MXU_LMEDS 4
#define MXU_RANSAC 8

#define MXU_FM_LMEDS_ONLY  MXU_LMEDS
#define MXU_FM_RANSAC_ONLY MXU_RANSAC
#define MXU_FM_LMEDS MXU_LMEDS
#define MXU_FM_RANSAC MXU_RANSAC

enum
{
    MXU_ITERATIVE = 0,
    MXU_EPNP = 1, // F.Moreno-Noguer, V.Lepetit and P.Fua "EPnP: Efficient Perspective-n-Point Camera Pose Estimation"
    MXU_P3P = 2 // X.S. Gao, X.-R. Hou, J. Tang, H.-F. Chang; "Complete Solution Classification for the Perspective-Three-Point Problem"
         };

MXUAPI(int) mxuFindFundamentalMat( const MxuMat* points1, const MxuMat* points2,
                                 MxuMat* fundamental_matrix,
                                 int method MXU_DEFAULT(MXU_FM_RANSAC),
                                 double param1 MXU_DEFAULT(3.), double param2 MXU_DEFAULT(0.99),
                                 MxuMat* status MXU_DEFAULT(NULL) );

/* For each input point on one of images
   computes parameters of the corresponding
   epipolar line on the other image */
MXUAPI(void) mxuComputeCorrespondEpilines( const MxuMat* points,
                                         int which_image,
                                         const MxuMat* fundamental_matrix,
                                         MxuMat* correspondent_lines );

/* Triangulation functions */

MXUAPI(void) mxuTriangulatePoints(MxuMat* projMatr1, MxuMat* projMatr2,
                                MxuMat* projPoints1, MxuMat* projPoints2,
                                MxuMat* points4D);

MXUAPI(void) mxuCorrectMatches(MxuMat* F, MxuMat* points1, MxuMat* points2,
                             MxuMat* new_points1, MxuMat* new_points2);


/* Computes the optimal new camera matrix according to the free scaling parameter alpha:
   alpha=0 - only valid pixels will be retained in the undistorted image
   alpha=1 - all the source image pixels will be retained in the undistorted image
     */
MXUAPI(void) mxuGetOptimalNewCameraMatrix( const MxuMat* camera_matrix,
                                         const MxuMat* dist_coeffs,
                                         MxuSize image_size, double alpha,
                                         MxuMat* new_camera_matrix,
                                         MxuSize new_imag_size MXU_DEFAULT(mxuSize(0,0)),
                                         MxuRect* valid_pixel_ROI MXU_DEFAULT(0),
                                         int center_principal_point MXU_DEFAULT(0));

/* Converts rotation vector to rotation matrix or vice versa */
MXUAPI(int) mxuRodrigues2( const MxuMat* src, MxuMat* dst,
                         MxuMat* jacobian MXU_DEFAULT(0) );

/* Finds perspective transformation between the object plane and image (view) plane */
MXUAPI(int) mxuFindHomography( const MxuMat* src_points,
                             const MxuMat* dst_points,
                             MxuMat* homography,
                             int method MXU_DEFAULT(0),
                             double ransacReprojThreshold MXU_DEFAULT(3),
                             MxuMat* mask MXU_DEFAULT(0));

/* Computes RQ decomposition for 3x3 matrices */
MXUAPI(void) mxuRQDecomp3x3( const MxuMat *matrixM, MxuMat *matrixR, MxuMat *matrixQ,
                           MxuMat *matrixQx MXU_DEFAULT(NULL),
                           MxuMat *matrixQy MXU_DEFAULT(NULL),
                           MxuMat *matrixQz MXU_DEFAULT(NULL),
                           MxuPoint3D64f *eulerAngles MXU_DEFAULT(NULL));

/* Computes projection matrix decomposition */
MXUAPI(void) mxuDecomposeProjectionMatrix( const MxuMat *projMatr, MxuMat *calibMatr,
                                         MxuMat *rotMatr, MxuMat *posVect,
                                         MxuMat *rotMatrX MXU_DEFAULT(NULL),
                                         MxuMat *rotMatrY MXU_DEFAULT(NULL),
                                         MxuMat *rotMatrZ MXU_DEFAULT(NULL),
                                         MxuPoint3D64f *eulerAngles MXU_DEFAULT(NULL));

/* Computes d(AB)/dA and d(AB)/dB */
MXUAPI(void) mxuCalcMatMulDeriv( const MxuMat* A, const MxuMat* B, MxuMat* dABdA, MxuMat* dABdB );

/* Computes r3 = rodrigues(rodrigues(r2)*rodrigues(r1)),
   t3 = rodrigues(r2)*t1 + t2 and the respective derivatives */
MXUAPI(void) mxuComposeRT( const MxuMat* _rvec1, const MxuMat* _tvec1,
                         const MxuMat* _rvec2, const MxuMat* _tvec2,
                         MxuMat* _rvec3, MxuMat* _tvec3,
                         MxuMat* dr3dr1 MXU_DEFAULT(0), MxuMat* dr3dt1 MXU_DEFAULT(0),
                         MxuMat* dr3dr2 MXU_DEFAULT(0), MxuMat* dr3dt2 MXU_DEFAULT(0),
                         MxuMat* dt3dr1 MXU_DEFAULT(0), MxuMat* dt3dt1 MXU_DEFAULT(0),
                         MxuMat* dt3dr2 MXU_DEFAULT(0), MxuMat* dt3dt2 MXU_DEFAULT(0) );
    
/* Projects object points to the view plane using
   the specified extrinsic and intrinsic camera parameters */
MXUAPI(void) mxuProjectPoints2( const MxuMat* object_points, const MxuMat* rotation_vector,
                              const MxuMat* translation_vector, const MxuMat* camera_matrix,
                              const MxuMat* distortion_coeffs, MxuMat* image_points,
                              MxuMat* dpdrot MXU_DEFAULT(NULL), MxuMat* dpdt MXU_DEFAULT(NULL),
                              MxuMat* dpdf MXU_DEFAULT(NULL), MxuMat* dpdc MXU_DEFAULT(NULL),
                              MxuMat* dpddist MXU_DEFAULT(NULL),
                              double aspect_ratio MXU_DEFAULT(0));

/* Finds extrinsic camera parameters from
   a few known corresponding point pairs and intrinsic parameters */
MXUAPI(void) mxuFindExtrinsicCameraParams2( const MxuMat* object_points,
                                          const MxuMat* image_points,
                                          const MxuMat* camera_matrix,
                                          const MxuMat* distortion_coeffs,
                                          MxuMat* rotation_vector,
                                          MxuMat* translation_vector,
                                          int use_extrinsic_guess MXU_DEFAULT(0) );

/* Computes initial estimate of the intrinsic camera parameters
   in case of planar calibration target (e.g. chessboard) */
MXUAPI(void) mxuInitIntrinsicParams2D( const MxuMat* object_points,
                                     const MxuMat* image_points,
                                     const MxuMat* npoints, MxuSize image_size,
                                     MxuMat* camera_matrix,
                                     double aspect_ratio MXU_DEFAULT(1.) );

#define MXU_CALIB_CB_ADAPTIVE_THRESH  1
#define MXU_CALIB_CB_NORMALIZE_IMAGE  2
#define MXU_CALIB_CB_FILTER_QUADS     4
#define MXU_CALIB_CB_FAST_CHECK       8

// Performs a fast check if a chessboard is in the input image. This is a workaround to
// a problem of mxuFindChessboardCorners being slow on images with no chessboard
// - src: input image
// - size: chessboard size
// Returns 1 if a chessboard can be in this image and findChessboardCorners should be called,
// 0 if there is no chessboard, -1 in case of error
MXUAPI(int) mxuCheckChessboard(IftImage* src, MxuSize size);

    /* Detects corners on a chessboard calibration pattern */
MXUAPI(int) mxuFindChessboardCorners( const void* image, MxuSize pattern_size,
                                    MxuPoint2D32f* corners,
                                    int* corner_count MXU_DEFAULT(NULL),
                                    int flags MXU_DEFAULT(MXU_CALIB_CB_ADAPTIVE_THRESH+MXU_CALIB_CB_NORMALIZE_IMAGE) );

/* Draws individual chessboard corners or the whole chessboard detected */
MXUAPI(void) mxuDrawChessboardCorners( MxuArr* image, MxuSize pattern_size,
                                     MxuPoint2D32f* corners,
                                     int count, int pattern_was_found );

#define MXU_CALIB_USE_INTRINSIC_GUESS  1
#define MXU_CALIB_FIX_ASPECT_RATIO     2
#define MXU_CALIB_FIX_PRINCIPAL_POINT  4
#define MXU_CALIB_ZERO_TANGENT_DIST    8
#define MXU_CALIB_FIX_FOCAL_LENGTH 16
#define MXU_CALIB_FIX_K1  32
#define MXU_CALIB_FIX_K2  64
#define MXU_CALIB_FIX_K3  128
#define MXU_CALIB_FIX_K4  2048
#define MXU_CALIB_FIX_K5  4096
#define MXU_CALIB_FIX_K6  8192
#define MXU_CALIB_RATIONAL_MODEL 16384

/* Finds intrinsic and extrinsic camera parameters
   from a few views of known calibration pattern */
MXUAPI(double) mxuCalibrateCamera2( const MxuMat* object_points,
                                const MxuMat* image_points,
                                const MxuMat* point_counts,
                                MxuSize image_size,
                                MxuMat* camera_matrix,
                                MxuMat* distortion_coeffs,
                                MxuMat* rotation_vectors MXU_DEFAULT(NULL),
                                MxuMat* translation_vectors MXU_DEFAULT(NULL),
                                int flags MXU_DEFAULT(0),
                                MxuTermCriteria term_crit MXU_DEFAULT(mxuTermCriteria(
                                    MXU_TERMCRIT_ITER+MXU_TERMCRIT_EPS,30,DBL_EPSILON)) );

/* Computes various useful characteristics of the camera from the data computed by
   mxuCalibrateCamera2 */
MXUAPI(void) mxuCalibrationMatrixValues( const MxuMat *camera_matrix,
                                MxuSize image_size,
                                double aperture_width MXU_DEFAULT(0),
                                double aperture_height MXU_DEFAULT(0),
                                double *fovx MXU_DEFAULT(NULL),
                                double *fovy MXU_DEFAULT(NULL),
                                double *focal_length MXU_DEFAULT(NULL),
                                MxuPoint2D64f *principal_point MXU_DEFAULT(NULL),
                                double *pixel_aspect_ratio MXU_DEFAULT(NULL));

#define MXU_CALIB_FIX_INTRINSIC  256
#define MXU_CALIB_SAME_FOCAL_LENGTH 512

/* Computes the transformation from one camera coordinate system to another one
   from a few correspondent views of the same calibration target. Optionally, calibrates
   both cameras */
MXUAPI(double) mxuStereoCalibrate( const MxuMat* object_points, const MxuMat* image_points1,
                               const MxuMat* image_points2, const MxuMat* npoints,
                               MxuMat* camera_matrix1, MxuMat* dist_coeffs1,
                               MxuMat* camera_matrix2, MxuMat* dist_coeffs2,
                               MxuSize image_size, MxuMat* R, MxuMat* T,
                               MxuMat* E MXU_DEFAULT(0), MxuMat* F MXU_DEFAULT(0),
                               MxuTermCriteria term_crit MXU_DEFAULT(mxuTermCriteria(
                                   MXU_TERMCRIT_ITER+MXU_TERMCRIT_EPS,30,1e-6)),
                               int flags MXU_DEFAULT(MXU_CALIB_FIX_INTRINSIC));

#define MXU_CALIB_ZERO_DISPARITY 1024

/* Computes 3D rotations (+ optional shift) for each camera coordinate system to make both
   views parallel (=> to make all the epipolar lines horizontal or vertical) */
MXUAPI(void) mxuStereoRectify( const MxuMat* camera_matrix1, const MxuMat* camera_matrix2,
                             const MxuMat* dist_coeffs1, const MxuMat* dist_coeffs2,
                             MxuSize image_size, const MxuMat* R, const MxuMat* T,
                             MxuMat* R1, MxuMat* R2, MxuMat* P1, MxuMat* P2,
                             MxuMat* Q MXU_DEFAULT(0),
                             int flags MXU_DEFAULT(MXU_CALIB_ZERO_DISPARITY),
                             double alpha MXU_DEFAULT(-1),
                             MxuSize new_image_size MXU_DEFAULT(mxuSize(0,0)),
                             MxuRect* valid_pix_ROI1 MXU_DEFAULT(0),
                             MxuRect* valid_pix_ROI2 MXU_DEFAULT(0));

/* Computes rectification transformations for uncalibrated pair of images using a set
   of point correspondences */
MXUAPI(int) mxuStereoRectifyUncalibrated( const MxuMat* points1, const MxuMat* points2,
                                        const MxuMat* F, MxuSize img_size,
                                        MxuMat* H1, MxuMat* H2,
                                        double threshold MXU_DEFAULT(5));


/* stereo correspondence parameters and functions */

#define MXU_STEREO_BM_NORMALIZED_RESPONSE  0
#define MXU_STEREO_BM_XSOBEL               1

/* Block matching algorithm structure */
typedef struct MxuStereoBMState
{
    // pre-filtering (normalization of input images)
    int preFilterType; // =MXU_STEREO_BM_NORMALIZED_RESPONSE now
    int preFilterSize; // averaging window size: ~5x5..21x21
    int preFilterCap; // the output of pre-filtering is clipped by [-preFilterCap,preFilterCap]
    
    // correspondence using Sum of Absolute Difference (SAD)
    int SADWindowSize; // ~5x5..21x21
    int minDisparity;  // minimum disparity (can be negative)
    int numberOfDisparities; // maximum disparity - minimum disparity (> 0)
    
    // post-filtering
    int textureThreshold;  // the disparity is only computed for pixels
                           // with textured enough neighborhood
    int uniquenessRatio;   // accept the computed disparity d* only if
                           // SAD(d) >= SAD(d*)*(1 + uniquenessRatio/100.)
                           // for any d != d*+/-1 within the search range.
    int speckleWindowSize; // disparity variation window
    int speckleRange; // acceptable range of variation in window
    
    int trySmallerWindows; // if 1, the results may be more accurate,
                           // at the expense of slower processing
    MxuRect roi1, roi2;
    int disp12MaxDiff;
    
    // temporary buffers
    MxuMat* preFilteredImg0;
    MxuMat* preFilteredImg1;
    MxuMat* slidingSumBuf;
    MxuMat* cost;
    MxuMat* disp;
} MxuStereoBMState;
    
#define MXU_STEREO_BM_BASIC 0
#define MXU_STEREO_BM_FISH_EYE 1
#define MXU_STEREO_BM_NARROW 2
        
MXUAPI(MxuStereoBMState*) mxuCreateStereoBMState(int preset MXU_DEFAULT(MXU_STEREO_BM_BASIC),
                                              int numberOfDisparities MXU_DEFAULT(0));
        
MXUAPI(void) mxuReleaseStereoBMState( MxuStereoBMState** state );

MXUAPI(void) mxuFindStereoCorrespondenceBM( const MxuArr* left, const MxuArr* right,
                                          MxuArr* disparity, MxuStereoBMState* state );

MXUAPI(MxuRect) mxuGetValidDisparityROI( MxuRect roi1, MxuRect roi2, int minDisparity,
                                      int numberOfDisparities, int SADWindowSize );

MXUAPI(void) mxuValidateDisparity( MxuArr* disparity, const MxuArr* cost,
                                 int minDisparity, int numberOfDisparities,
                                 int disp12MaxDiff MXU_DEFAULT(1) );

/* Reprojects the computed disparity image to the 3D space using the specified 4x4 matrix */
MXUAPI(void)  mxuReprojectImageTo3D( const MxuArr* disparityImage,
                                   MxuArr* _3dImage, const MxuMat* Q,
                                   int handleMissingValues MXU_DEFAULT(0) );

#ifdef __cplusplus
}
#endif

//////////////////////////////////////////////////////////////////////////////////////////
class MXU_EXPORTS MxuLevMarq
{
public:
    MxuLevMarq();
    MxuLevMarq( int nparams, int nerrs, MxuTermCriteria criteria=
              mxuTermCriteria(MXU_TERMCRIT_EPS+MXU_TERMCRIT_ITER,30,DBL_EPSILON),
              bool completeSymmFlag=false );
    ~MxuLevMarq();
    void init( int nparams, int nerrs, MxuTermCriteria criteria=
              mxuTermCriteria(MXU_TERMCRIT_EPS+MXU_TERMCRIT_ITER,30,DBL_EPSILON),
              bool completeSymmFlag=false );
    bool update( const MxuMat*& param, MxuMat*& J, MxuMat*& err );
    bool updateAlt( const MxuMat*& param, MxuMat*& JtJ, MxuMat*& JtErr, double*& errNorm );

    void clear();
    void step();
    enum { DONE=0, STARTED=1, CALC_J=2, CHECK_ERR=3 };

    mxu::Ptr<MxuMat> mask;
    mxu::Ptr<MxuMat> prevParam;
    mxu::Ptr<MxuMat> param;
    mxu::Ptr<MxuMat> J;
    mxu::Ptr<MxuMat> err;
    mxu::Ptr<MxuMat> JtJ;
    mxu::Ptr<MxuMat> JtJN;
    mxu::Ptr<MxuMat> JtErr;
    mxu::Ptr<MxuMat> JtJV;
    mxu::Ptr<MxuMat> JtJW;
    double prevErrNorm, errNorm;
    int lambdaLg10;
    MxuTermCriteria criteria;
    int state;
    int iters;
    bool completeSymmFlag;
};
namespace mxu
{
    
//! converts rotation vector to rotation matrix or vice versa using Rodrigues transformation
MXU_EXPORTS_W void Rodrigues(InputArray src, OutputArray dst, OutputArray jacobian=noArray());

//! type of the robust estimation algorithm
enum
{
    LMEDS=MXU_LMEDS, //!< least-median algorithm
    RANSAC=MXU_RANSAC //!< RANSAC algorithm
};

//! computes the best-fit perspective transformation mapping srcPoints to dstPoints.
MXU_EXPORTS_W Mat findHomography( InputArray srcPoints, InputArray dstPoints,
                                 int method=0, double ransacReprojThreshold=3,
                                 OutputArray mask=noArray());

//! variant of findHomography for backward compatibility
MXU_EXPORTS Mat findHomography( InputArray srcPoints, InputArray dstPoints,
                               OutputArray mask, int method=0, double ransacReprojThreshold=3);
    
}
#endif
