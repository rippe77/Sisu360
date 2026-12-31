#include <sisu360/sisu360.hpp>
#include <iostream>
#include <string_view>
#ifdef WITH_OPENCV
#include <opencv2/imgproc.hpp>
#endif
int main(int argc,char** argv) try {
    const bool sphere = argc == 3 && std::string_view(argv[2]) == "--equirect";
    if (argc != 2 && !sphere) {
        std::cerr << "usage: views recording [--equirect]\n";
        return 2;
    }
    sisu360::Options options;
    if (sphere) options.layout = "equirect";
    auto source=sisu360::open(argv[1], options);
    auto frame=source.next();
    if(!frame) return 1;
    auto count=source.decoded();
    sisu360::View v{640,360};
    auto front=frame->render(v);
    v.yaw=90;
    auto side=frame->render(v);
    if(count!=source.decoded() || front.pixels==side.pixels) return 1;
    std::cout<<source.info().model<<" PTS "<<frame->pts()<<" tracks decoded "<<count<<" views 2\n";
    source.close();
#ifdef WITH_OPENCV
    cv::Mat bgr(front.height,front.width,CV_8UC3,front.data(),front.stride),gray;
    cv::cvtColor(bgr,gray,cv::COLOR_BGR2GRAY);
    std::cout<<"gray mean "<<cv::mean(gray)[0]<<"\n";
#endif
    return frame->render(v).pixels!=side.pixels;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
