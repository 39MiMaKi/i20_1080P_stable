#pragma once
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <ctime>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include "file_manager.h"

using namespace std::chrono;

// Data structure for storing a single frame of data
struct FrameData {
    system_clock::time_point timestamp;
    int respirationRate;
    int heartRate;
    float activityLevel;
    bool sleepState;
    bool inView;

    // Constructor
    FrameData(int respRate, int heartR, float activityLvl, bool sleepSt, bool inVw)
        : respirationRate(respRate), heartRate(heartR),
        activityLevel(activityLvl), sleepState(sleepSt), inView(inVw) {
        timestamp = system_clock::now();
    }
};

std::string format_time(const std::chrono::system_clock::time_point& time, const std::string& format) {
    auto as_time_t = std::chrono::system_clock::to_time_t(time);
    struct tm timeinfo;

#ifdef _WIN32
    localtime_s(&timeinfo, &as_time_t); // Windows 使用 localtime_s
#else
    localtime_r(&as_time_t, &timeinfo); // Linux 使用 localtime_r
#endif

    std::ostringstream oss;
    oss << std::put_time(&timeinfo, format.c_str());
    return oss.str();
}


// Class responsible for data management and file operations
class DataLogger {
private:
    const std::string Path; // 路径用于存放文件
    std::string Filename; // 高频文件名
    std::ofstream File;
    std::vector<FrameData> frameBuffer; // 用于存储数据的缓冲区
    std::vector<std::string> processedFiles; // 用于存储处理过的文件名
    const int highFreqInterval = 60; // 高频文件写入间隔（秒）
    const int frameRate = 15; // 帧率
    const int framesPerInterval = frameRate * highFreqInterval; // 每个间隔的帧数

    int frameCounter = 0; // 帧计数器

    FileManager fileManager;
    system_clock::time_point lastUpdate;

    FrameData processFrameData(const std::vector<FrameData>& dataBuffer) {
        if (dataBuffer.empty()) {
            return FrameData(0, 0, 0.0f, false, false); // 返回一个空的 FrameData 对象
        }

        // 初始化聚合数据的变量
        int totalRespRate = 0;
        int totalHeartRate = 0;
        float totalActivityLevel = 0.0;
        int countRespRate = 0;
        int countHeartRate = 0;
        int countActivityLevel = 0;
        int sleepStateCount = 0;
        int inViewCount = 0;

        // 遍历 dataBuffer 中的所有帧数据
        for (const auto& data : dataBuffer) {
            if (data.respirationRate > 0) {
                totalRespRate += data.respirationRate;
                countRespRate++;
            }
            if (data.heartRate > 0) {
                totalHeartRate += data.heartRate;
                countHeartRate++;
            }
            if (data.activityLevel > 0) {
                totalActivityLevel += data.activityLevel;
                countActivityLevel++;
            }
            sleepStateCount += data.sleepState;
            inViewCount += data.inView;
        }

        // 计算平均值和多数值
        int avgRespRate = (countRespRate > 0) ? totalRespRate / countRespRate : 0;
        int avgHeartRate = (countHeartRate > 0) ? totalHeartRate / countHeartRate : 0;
        float avgActivityLevel = (countActivityLevel > 0) ? totalActivityLevel / countActivityLevel : 0.0f;
        bool majoritySleepState = (sleepStateCount > dataBuffer.size() / 2);
        bool majorityInView = (inViewCount > dataBuffer.size() / 2);

        return FrameData(avgRespRate, avgHeartRate, avgActivityLevel,
            majoritySleepState, majorityInView);
    }

    void updateFilename(bool isNewFile = true) {
        auto now = system_clock::now();
        std::string fileNamePart = "Date_" + format_time(now, "%Y%m%d_%H%M") + (isNewFile ? ".csv.tmp" : ".csv");
        Filename = Path + "/" + fileNamePart;
    }

    std::string finalizeFile() {
        if (File.is_open()) {
            File.close();
        }
        std::string finalName = Filename.substr(0, Filename.find(".tmp"));
        std::rename(Filename.c_str(), finalName.c_str());
        return finalName;
    }

    void processAllTmpFiles() {
        std::vector<std::string> tmpFiles = fileManager.getAllFiles(Path, ".tmp");
        for (const std::string& tmpFile : tmpFiles) {
            if (!tmpFile.empty()) {
                Filename = tmpFile;
                std::string finalName = finalizeFile();  // 处理文件并获取最终文件名
                processedFiles.push_back(finalName);  // 存储最终文件名
            }
        }
    }

    // Writes data to file
    void writeData(const FrameData& data) {
        // 检查文件是否已经打开
        if (!File.is_open()) {
            // 尝试打开文件，以追加模式
            File.open(Filename, std::ios::out | std::ios::app);

            // 检查文件是否是新创建的（文件大小为0）
            if (File.tellp() == 0) {
                // 写入标题行
                File << "timestamp,rr,hr,act,awake,inbed\n";
            }
        }

        // 写入数据
        File << format_time(data.timestamp, "%Y-%m-%d %H:%M:%S") << "," << data.respirationRate << ","
            << data.heartRate << "," << data.activityLevel << ","
            << data.sleepState << "," << data.inView << "\n";
    }


    void logData(const FrameData& data) {
        auto now = system_clock::now();
        bool newHour = now - lastUpdate >= std::chrono::hours(1);

        if (newHour) {
            lastUpdate = now;

            // 如果文件是开启的，先关闭它
            if (File.is_open()) {
                File.close();
            }

            std::string finalName = finalizeFile();  // 处理文件并获取最终文件名
            processedFiles.push_back(finalName);  // 存储最终文件名

            updateFilename();  // 创建新文件名
        }

        // 写入数据
        writeData(data);
    }

    // Close files if they are open
    void closeFiles() {
        if (File.is_open()) {
            File.close();
        }
    }

public:
    DataLogger(const std::string& Path)
        : Path(Path),
        lastUpdate(system_clock::now()),
        fileManager(Path) {
        processAllTmpFiles();  // 处理所有.tmp文件
        updateFilename();  // 创建新文件
    }

    void accumulateAndProcessFrameData(const FrameData& data) {
        frameBuffer.push_back(data);
        frameCounter++;

        if (frameCounter >= framesPerInterval) {
            // 处理这累计的帧数据并获取聚合结果
            FrameData aggregatedData = processFrameData(frameBuffer);

            // 调用 logData 传入聚合后的数据
            logData(aggregatedData);

            // 重置计数器和清空缓冲区
            frameCounter = 0;
            frameBuffer.clear();
        }
    }

    std::vector<std::string> getAndClearProcessedFiles() {
        std::vector<std::string> temp;
        if (!processedFiles.empty())
        {
            temp = processedFiles; // 复制文件名列表
            processedFiles.clear(); // 清空原列表
        }
        return temp; // 返回复制的列表
    }

    // Destructor
    ~DataLogger() {
        closeFiles();
    }
};


