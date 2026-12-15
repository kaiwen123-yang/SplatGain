// Linux-only, one scanline of decoded pixels plus the caller's integer grid.
#include <png.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <unistd.h>

extern "C" int read_grid(int fd, unsigned width, unsigned height,
                         int bits, int type, int rgb, unsigned stride,
                         unsigned char* dst, size_t bytes) {
    if(!stride || !dst) return 1;
    const unsigned offset=(stride-1)/2;
    if(offset>=height || offset>=width) return 1;
    const size_t cols=1+(width-offset-1)/stride;
    const size_t rows=1+(height-offset-1)/stride;
    const size_t size=rgb?3:(bits==16?2:1);
    if(cols>bytes/size/rows || cols*rows*size!=bytes) return 1;
    const int own=dup(fd);
    if(own<0) return 2;
    FILE* input=fdopen(own,"rb");
    if(!input) { close(own); return 2; }
    png_structp png=png_create_read_struct(PNG_LIBPNG_VER_STRING,nullptr,nullptr,nullptr);
    if(!png) { fclose(input); return 3; }
    png_infop info=png_create_info_struct(png);
    if(!info) { png_destroy_read_struct(&png,nullptr,nullptr); fclose(input); return 3; }
    // libpng uses longjmp. Keep the pointer volatile and avoid C++ destructors.
    png_bytep volatile line=nullptr;
    if(setjmp(png_jmpbuf(png))) {
        free(line);
        png_destroy_read_struct(&png,&info,nullptr);
        fclose(input);
        return 4;
    }
    png_init_io(png,input);
    png_read_info(png,info);
    if(png_get_image_width(png,info)!=width || png_get_image_height(png,info)!=height ||
       png_get_bit_depth(png,info)!=bits || png_get_color_type(png,info)!=type ||
       png_get_interlace_type(png,info)!=PNG_INTERLACE_NONE)
        png_error(png,"Header changed or interlaced PNG");
    const bool gray16=type==PNG_COLOR_TYPE_GRAY && bits==16;
    if(rgb && !gray16) {
        if(type==PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
        if(type==PNG_COLOR_TYPE_GRAY && bits<8) png_set_expand_gray_1_2_4_to_8(png);
        if(bits==16) png_set_strip_16(png);
        if(type==PNG_COLOR_TYPE_GRAY || type==PNG_COLOR_TYPE_GRAY_ALPHA)
            png_set_gray_to_rgb(png);
        png_set_strip_alpha(png);
    } else if(!gray16 && !(type==PNG_COLOR_TYPE_GRAY && bits==8)) {
        png_error(png,"Depth must be 8 or 16 bit grayscale");
    }
    png_read_update_info(png,info);
    const size_t row_bytes=png_get_rowbytes(png,info);
    if(row_bytes!=size_t(width)*(gray16?2:size))
        png_error(png,"Unexpected PNG row size");
    line=static_cast<png_bytep>(malloc(row_bytes));
    if(!line) png_error(png,"Cannot allocate PNG row");
    for(unsigned y=0; y<height; ++y) {
        png_read_row(png,line,nullptr);
        if(y<offset || (y-offset)%stride) continue;
        for(size_t x=offset; x<width; x+=stride) {
            if(gray16) {
                const uint16_t z=uint16_t((line[2*x]<<8)|line[2*x+1]);
                if(rgb) {
                    // Pillow converts integer luminance to RGB by saturation.
                    dst[0]=dst[1]=dst[2]=z>255?255:static_cast<unsigned char>(z);
                    dst+=3;
                } else {
                    *reinterpret_cast<uint16_t*>(dst)=z;
                    dst+=2;
                }
            } else if(rgb) {
                dst[0]=line[3*x]; dst[1]=line[3*x+1]; dst[2]=line[3*x+2];
                dst+=3;
            } else {
                *dst++=line[x];
            }
        }
    }
    png_read_end(png,nullptr);
    free(line);
    png_destroy_read_struct(&png,&info,nullptr);
    fclose(input);
    return 0;
}
