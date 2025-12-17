#pragma once

/*
 * IBABY_SET_ALGO_OVERRIDE_CFG = 0xFFFF5,
 * IBABY_GET_ALGO_OVERRIDE_CFG = 0xFFFF6,
 */

/* 强制 1 字节对齐，保证与网络字节流一一对应 */
#pragma pack(push, 1)

/* 矩形框结构 */
typedef struct {
	float x;      // 左上角 x 坐标（归一化 0.0-1.0）
	float y;      // 左上角 y 坐标（归一化 0.0-1.0）
	float width;  // 宽度（归一化 0.0-1.0）
	float height; // 高度（归一化 0.0-1.0）
} IBABY_Rect;

typedef enum {
	IBABY_ALGO_MASK_ROI_ENABLED   = 1 << 0,
	IBABY_ALGO_MASK_ROI_FRAME     = 1 << 1,
	IBABY_ALGO_MASK_FACE_ENABLED  = 1 << 2,
	IBABY_ALGO_MASK_FACE_FRAME    = 1 << 3,
	IBABY_ALGO_MASK_FACE_ANGLE    = 1 << 4,
	IBABY_ALGO_MASK_BODY_ENABLED  = 1 << 5,
	IBABY_ALGO_MASK_BODY_FRAME    = 1 << 6,
} IBABY_AlgoUpdateMask;

struct IBABY_AlgoOverrideCfgData {
	// Version number of this structure. Initial version is 1.
	// Used for compatibility check between client and firmware.
	unsigned int version;

	// Bitmask indicating which fields have been updated by the client.
	// Use IBABY_AlgoUpdateMask enum values to set the bits.
	unsigned int updateMask;

	// Video resolution index used by the algorithm for interpreting coordinates.
	// 0: 320p, 1: 480p, 2: 720p, 3: 1080p, 4: 2K.
	unsigned short videoResolution;

	// Bool value indicating whether the ROI is enabled. 0: disabled, 1: enabled.
	unsigned char roiEnabled;

	// Rectangle defining the region of interest (ROI) in the video frame.
	// Coordinates are normalized to [0.0, 1.0] relative to frame width and height of the `videoResolution`.
	IBABY_Rect roiFrame;

	// Bool value indicating whether the face detection is enabled. 0: disabled, 1: enabled.
	unsigned char faceEnabled;

	// Rectangle defining the face frame.
	// Coordinates are normalized to [0.0, 1.0] relative to frame width and height of the `videoResolution`.
	IBABY_Rect faceFrame;

	// Head orientation angle relative to the camera's vertical axis.
	// Positive angles rotate counter‑clockwise from 0°, which points straight ahead.
	// 0   → directly in front of the camera
	// +90 → head turned to the right (pixel's right side)
	// -90 → head turned to the left
	// +180 / -180 → head turned all the way around (behind the camera).
	// Range: –180° to +180°
	//
	//  			 0
	//  	  ┌────────────┐
	//  	  │            │
	//    -90 │            │ 90
	//  	  │            │
	//  	  └────────────┘
	//  		   ±180
	short faceAngle;

	// Bool value indicating whether the body detection is enabled.
	unsigned char bodyEnabled;

	// Rectangle defining the body frame.
	// Coordinates are normalized to [0.0, 1.0] relative to frame width and height of the `videoResolution`.
	IBABY_Rect bodyFrame;

	// Reserved for future use.
	unsigned char reserved[16];
};
typedef struct IBABY_AlgoOverrideCfgData IBABY_AlgoOverrideCfgData;

/* 恢复默认对齐 */
#pragma pack(pop)