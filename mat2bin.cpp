#include "mat2bin.h"

mat2bin::mat2bin(const std::string path)
{
	fs = std::ofstream(path, std::fstream::binary);
}

void mat2bin::save_mat(cv::Mat& mat)
{
	// initialize header
	if (init_header == false)
	{
		// std::cout << "open fs file" << std::endl;
		channels = mat.channels();
		depth = mat.depth();

		fs.write((char*)&mat.rows, sizeof(int));
		fs.write((char*)&mat.cols, sizeof(int));
		fs.write((char*)&channels, sizeof(int));
		fs.write((char*)&depth, sizeof(int));

		init_header = true;
	}

	// save data
	if (mat.isContinuous())
	{
		fs.write(mat.ptr<char>(0), (mat.dataend - mat.datastart));
	}
	else
	{
		for (int r = 0; r < mat.rows; ++r)
		{
			fs.write(mat.ptr<char>(r), CV_ELEM_SIZE1(depth) * mat.cols * channels);
		}
	}
}

void mat2bin::close()
{
	fs.close();
}
