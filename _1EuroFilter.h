#pragma once
#include <stdio.h>
#include <iostream>
#include <math.h>

template<typename X, typename T>//X,T是滤波器输入,和时间戳的数据类型
class _1EuroFilter
{
public:
	_1EuroFilter(float Fcmin, float beta);//Fcmin 是最小截止频率  beta 是速度系数
	X calculate(X input, T timestamp);

private:
	T this_timestamp;//这一个采样点的时间戳
	T last_timestamp;//上一个采样点的时间戳
	
	float Fcmin;
	float beta;
	bool is_first_x;
	T last_output;
};

template<typename X, typename T>
_1EuroFilter<X,T>::_1EuroFilter(float Fcmin, float beta)
{
	this->Fcmin = Fcmin;
	this->beta = beta;
	is_first_x = true;
}

template<typename X, typename T>
X _1EuroFilter<X, T>::calculate(X x, T timestamp)
{
	if (is_first_x)
	{
		this_timestamp = timestamp;
		last_output = x;
		is_first_x = false;

		return x;
	}

	last_timestamp = this_timestamp;
	this_timestamp = timestamp;

	T Te = this_timestamp - last_timestamp;//采样周期

	float dx = (x - last_output) / Te;//输入的微分

	float Fc = Fcmin + beta * abs(dx);//截止频率

	float t = 1 / (2 * 3.14 * Fc);//时间常数

	float alpha = 1 / (1 + (t / Te));//平滑因子

	last_output = alpha * x + (1 - alpha) * last_output;

	return last_output;
}
