#ifndef FILE_MANAGER_H
#define FILE_MANAGER_H

#include <iostream>
#include <vector>
#include <string>
#include <ctime>
#include <cstdio>
#include <sstream>
#include <iomanip>
#ifdef _WIN32
#include <io.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <cstring>
#endif
#include <fstream>

class FileManager {
public:
    FileManager(const std::string& directory) : dirPath(directory) {}

    // Windows 版本的 GetAllFiles 和 GetAllFormatFiles
#ifdef _WIN32
     // 获取所有的文件名
    void GetAllFiles(const std::string& path, std::vector<std::string>& files) {
        intptr_t hFile;  // 使用 intptr_t 类型
        _finddata_t fileinfo;
        std::string searchPath = path + "\\*";  // 构建搜索路径

        hFile = _findfirst(searchPath.c_str(), &fileinfo);
        if (hFile == -1L) {  // 检查是否成功打开目录
            std::cerr << "Error opening directory: " << searchPath << std::endl;
            return;
        }

        do {
            if (strcmp(fileinfo.name, ".") != 0 && strcmp(fileinfo.name, "..") != 0) {
                std::string fullPath = path + "\\" + fileinfo.name;  // 构建完整路径
                if (fileinfo.attrib & _A_SUBDIR) {
                    GetAllFiles(fullPath, files);  // 递归调用以遍历子目录
    }
                else {
                    files.push_back(fullPath);  // 将文件路径添加到向量中
                }
}
        } while (_findnext(hFile, &fileinfo) == 0);  // 继续寻找下一个文件或目录

        _findclose(hFile);  // 关闭查找句柄
    }

    // 获取特定格式的文件名
    void GetAllFormatFiles(const std::string& path, std::vector<std::string>& files, const std::string& format) {
        intptr_t hFile;
        _finddata_t fileinfo;
        std::string searchPath = path + "\\*" + format;

        hFile = _findfirst(searchPath.c_str(), &fileinfo);
        if (hFile == -1L) {
            std::cerr << "Error finding files with format " << format << " in directory: " << searchPath << std::endl;
            return;
        }

        do {
            if (!(fileinfo.attrib & _A_SUBDIR)) {
                files.push_back(path + "\\" + fileinfo.name);
            }
        } while (_findnext(hFile, &fileinfo) == 0);

        _findclose(hFile);
    }
#else
// Linux 版本的 GetAllFiles 和 GetAllFormatFiles
    void GetAllFiles(const std::string& path, std::vector<std::string>& files) {
        DIR* dir = opendir(path.c_str());
        if (dir == nullptr) {
            std::cerr << "Error opening directory: " << path << std::endl;
            return;
        }

        struct dirent* entry;
        while ((entry = readdir(dir)) != nullptr) {
            if (entry->d_type == DT_REG) { // 如果是一个文件
                files.push_back(path + "/" + entry->d_name);
            }
            else if (entry->d_type == DT_DIR) { // 如果是一个目录
                std::string name = entry->d_name;
                if (name != "." && name != "..") {
                    GetAllFiles(path + "/" + name, files); // 递归调用
                }
            }
        }

        closedir(dir);
    }

    void GetAllFormatFiles(const std::string& path, std::vector<std::string>& files, const std::string& format) {
        DIR* dir = opendir(path.c_str());
        if (dir == nullptr) {
            std::cerr << "Error opening directory: " << path << std::endl;
            return;
        }

        struct dirent* entry;
        while ((entry = readdir(dir)) != nullptr) {
            if (entry->d_type == DT_REG) { // 如果是一个文件
                std::string filename = entry->d_name;
                if (filename.find(format) != std::string::npos) { // 检查文件格式
                    files.push_back(path + "/" + filename);
                }
            }
            else if (entry->d_type == DT_DIR) { // 如果是一个目录
                std::string name = entry->d_name;
                if (name != "." && name != "..") {
                    GetAllFormatFiles(path + "/" + name, files, format); // 递归调用
                }
            }
        }

        closedir(dir);
    }
#endif

    // 重载getAllFiles函数，接受可选的文件格式参数
    std::vector<std::string> getAllFiles(const std::string& path, const std::string& format = "") {
        std::vector<std::string> files;
        if (format.empty()) {
            GetAllFiles(path, files);
        }
        else {
            GetAllFormatFiles(path, files, format);
        }
        return files;
    }

    // 删除过旧的文件
    void deleteOldCSVFiles(int daysToKeep) {
        auto files = getAllFiles(dirPath, ".csv"); // 指定格式为.csv
        deleteOldFiles(files, daysToKeep);
    }

private:
    std::string dirPath;

    // 解析文件名中的日期，并返回time_t格式的时间
    time_t parseFilenameToTime(const std::string& filepath) {
        // 查找最后一个反斜杠的位置
        size_t lastSlashPos = filepath.rfind('\\');
        if (lastSlashPos == std::string::npos) {
            std::cerr << "Invalid file path: " << filepath << std::endl;
            return -1;
        }

        // 从找到的位置提取文件名
        std::string filename = filepath.substr(lastSlashPos + 1);

        // 现在，提取日期部分
        std::string datePart = filename.substr(5, 15);  // "YYYYMMDD_HHMM"

        // 解析日期和时间
        std::tm tm = {};
        std::stringstream ss(datePart);
        ss >> std::get_time(&tm, "%Y%m%d_%H%M");

        // 检查解析是否成功
        if (ss.fail()) {
            std::cerr << "Date parsing failed for: " << filename << std::endl;
            return -1;
        }

        return std::mktime(&tm);
    }

    // 删除旧文件
    void deleteOldFiles(const std::vector<std::string>& files, int daysToKeep) {
        std::time_t now = std::time(nullptr);
        std::time_t cutoff = now - (daysToKeep * 24 * 60 * 60); // 将保留天数转换为秒

        for (const std::string& file : files) {
            std::time_t fileTime = parseFilenameToTime(file);
            std::cout << "time = " << fileTime << std::endl;
            if (fileTime < cutoff) {
                if (std::remove(file.c_str()) == 0) {
                    std::cout << "Deleted old file: " << file << std::endl;
                }
                else {
                    std::cerr << "Error deleting file: " << file << std::endl;
                }
            }
        }
    }
};

#endif // FILE_MANAGER_H