#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static long long cross(const cv::Point& o, const cv::Point& a, const cv::Point& b) {
    return static_cast<long long>(a.x - o.x) * (b.y - o.y) -
           static_cast<long long>(a.y - o.y) * (b.x - o.x);
}

// Manual convex hull (Monotonic Chain), returns hull in counterclockwise order.
static std::vector<cv::Point> convexHullManual(std::vector<cv::Point> pts) {
    if (pts.size() <= 1) return pts;
    std::sort(pts.begin(), pts.end(), [](const cv::Point& a, const cv::Point& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    if (pts.size() <= 1) return pts;

    std::vector<cv::Point> lower;
    for (const auto& p : pts) {
        while (lower.size() >= 2 &&
               cross(lower[lower.size() - 2], lower[lower.size() - 1], p) <= 0) {
            lower.pop_back();
        }
        lower.push_back(p);
    }
    std::vector<cv::Point> upper;
    for (int i = static_cast<int>(pts.size()) - 1; i >= 0; --i) {
        const auto& p = pts[i];
        while (upper.size() >= 2 &&
               cross(upper[upper.size() - 2], upper[upper.size() - 1], p) <= 0) {
            upper.pop_back();
        }
        upper.push_back(p);
    }
    lower.pop_back();
    upper.pop_back();
    lower.insert(lower.end(), upper.begin(), upper.end());
    return lower;
}

static bool isConvexByHull(const std::vector<cv::Point>& poly) {
    if (poly.size() < 3) return false;
    std::vector<cv::Point> hull = convexHullManual(poly);
    if (hull.size() != poly.size()) return false;
    // All polygon points must be in the hull
    for (const auto& p : poly) {
        if (std::find(hull.begin(), hull.end(), p) == hull.end()) return false;
    }
    return true;
}

static double angleCos(const cv::Point& a, const cv::Point& b, const cv::Point& c) {
    cv::Point2f ab = a - b;
    cv::Point2f cb = c - b;
    double dot = ab.x * cb.x + ab.y * cb.y;
    double denom = std::sqrt((ab.x * ab.x + ab.y * ab.y) * (cb.x * cb.x + cb.y * cb.y)) + 1e-9;
    return dot / denom;
}

static std::string classifyShape(const std::vector<cv::Point>& contour,
                                 const std::vector<cv::Point>& approx,
                                 double minCircularity,
                                 double aspectTol) {
    auto isRegularPolygon = [&](int n, double maxLenCv, double maxCosAbs) -> bool {
        if (static_cast<int>(approx.size()) != n) return false;
        std::vector<double> lens;
        lens.reserve(n);
        for (int i = 0; i < n; ++i) {
            cv::Point2f a = approx[i];
            cv::Point2f b = approx[(i + 1) % n];
            double len = cv::norm(a - b);
            lens.push_back(len);
        }
        double mean = 0.0;
        for (double v : lens) mean += v;
        mean /= std::max(1, n);
        if (mean < 1e-3) return false;
        double var = 0.0;
        for (double v : lens) var += (v - mean) * (v - mean);
        var /= std::max(1, n);
        double cv = std::sqrt(var) / mean;
        if (cv > maxLenCv) return false;

        double maxCos = 0.0;
        for (int i = 0; i < n; ++i) {
            const cv::Point& p0 = approx[i];
            const cv::Point& p1 = approx[(i + 1) % n];
            const cv::Point& p2 = approx[(i + 2) % n];
            maxCos = std::max(maxCos, std::abs(angleCos(p0, p1, p2)));
        }
        return maxCos < maxCosAbs;
    };

    auto isCircleLike = [&]() -> bool {
        // Use original contour for smoother circularity (more tolerant)
        double peri = cv::arcLength(contour, true);
        double area = cv::contourArea(contour);
        double circularity = 4.0 * CV_PI * area / (peri * peri + 1e-6);
        if (circularity < minCircularity) return false;
        cv::Point2f c;
        float r = 0.0f;
        cv::minEnclosingCircle(contour, c, r);
        double circleArea = CV_PI * r * r + 1e-6;
        double fill = area / circleArea;
        return fill > 0.75;
    };

    auto rectByMinArea = [&](const std::vector<cv::Point>& pts) -> std::string {
        if (pts.empty()) return "Poligono";
        cv::RotatedRect rr = cv::minAreaRect(pts);
        float w = rr.size.width;
        float h = rr.size.height;
        if (w < 1.0f || h < 1.0f) return "Poligono";
        float ar = std::max(w, h) / std::min(w, h);
        if (ar < (1.0f + aspectTol)) return "Cuadrado";
        return "Rectangulo";
    };
    if (approx.size() == 3) return "Triangulo";
    if (approx.size() == 4) {
        // Check right angles for rectangle/square
        double maxCos = 0.0;
        for (int i = 0; i < 4; ++i) {
            const cv::Point& p0 = approx[i];
            const cv::Point& p1 = approx[(i + 1) % 4];
            const cv::Point& p2 = approx[(i + 2) % 4];
            maxCos = std::max(maxCos, std::abs(angleCos(p0, p1, p2)));
        }
        if (maxCos < 0.35) {
            return rectByMinArea(approx);
        }
    }
    if (isRegularPolygon(5, 0.25, 0.5)) return "Pentagono";
    if (isRegularPolygon(6, 0.25, 0.5)) return "Hexagono";

    // If approx has extra points but contour looks rectangular, classify it
    if (approx.size() >= 4 && approx.size() <= 8) {
        double area = cv::contourArea(contour);
        cv::RotatedRect rr = cv::minAreaRect(contour);
        double rectArea = std::max(1.0, static_cast<double>(rr.size.width) * rr.size.height);
        double extent = area / rectArea;
        if (extent > 0.80) return rectByMinArea(contour);
    }

    if (isCircleLike()) return "Circulo";

    return "Poligono";
}

static void drawLabel(cv::Mat& img, const std::string& text, const cv::Point& pos) {
    int font = cv::FONT_HERSHEY_SIMPLEX;
    double scale = 0.6;
    int thickness = 2;
    int baseline = 0;
    cv::Size sz = cv::getTextSize(text, font, scale, thickness, &baseline);
    cv::rectangle(img, pos + cv::Point(0, baseline), pos + cv::Point(sz.width, -sz.height), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(img, text, pos, font, scale, cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
}

struct Detection {
    std::vector<cv::Point> approx;
    cv::Point2f centroid;
    std::string label;
};

// Preprocess: grayscale -> blur
static void preprocessFrame(const cv::Mat& frameBgr, cv::Mat& gray, cv::Mat& blur) {
    cv::cvtColor(frameBgr, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 1.4);
}

// Edge detection
static void detectEdges(const cv::Mat& blur, cv::Mat& edges, int cannyLow, int cannyHigh) {
    cv::Canny(blur, edges, cannyLow, cannyHigh);
}

// Find contours from edges (optionally close small gaps)
static void findShapeContours(const cv::Mat& edges, std::vector<std::vector<cv::Point>>& contours, int morphIters) {
    cv::Mat clean;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    if (morphIters > 0) {
        cv::morphologyEx(edges, clean, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), morphIters);
    } else {
        clean = edges;
    }
    // Light dilation helps close small gaps in edges
    cv::dilate(clean, clean, kernel, cv::Point(-1, -1), 1);
    cv::findContours(clean, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
}

// Compute centroid safely
static bool contourCentroid(const std::vector<cv::Point>& c, cv::Point2f& out) {
    cv::Moments m = cv::moments(c);
    if (std::abs(m.m00) < 1e-6) return false;
    out = cv::Point2f(static_cast<float>(m.m10 / m.m00), static_cast<float>(m.m01 / m.m00));
    return true;
}

// Full detection pipeline
static std::vector<Detection> detectShapes(const cv::Mat& frameBgr,
                                           cv::Mat& debugEdges,
                                           int approxPct,
                                           int morphIters,
                                           int cannyLow,
                                           int cannyHigh,
                                           double minAreaFrac,
                                           double minCircularity,
                                           double aspectTol) {
    std::vector<Detection> out;
    if (frameBgr.empty()) return out;

    // 1) Preprocess
    cv::Mat gray, blur;
    preprocessFrame(frameBgr, gray, blur);

    // 2) Edge detection
    detectEdges(blur, debugEdges, cannyLow, cannyHigh);

    // 3) Contours
    std::vector<std::vector<cv::Point>> contours;
    findShapeContours(debugEdges, contours, morphIters);

    const double frameArea = static_cast<double>(frameBgr.cols) * frameBgr.rows;
    const double minArea = std::max(80.0, frameArea * minAreaFrac);
    const int borderPad = 3;
    double approx = std::max(1, approxPct) / 100.0;

    for (const auto& c : contours) {
        double area = cv::contourArea(c);
        if (area < minArea) continue;
        if (area > frameArea * 0.85) continue;

        cv::Rect box = cv::boundingRect(c);
        if (box.x <= borderPad || box.y <= borderPad ||
            box.x + box.width >= frameBgr.cols - borderPad ||
            box.y + box.height >= frameBgr.rows - borderPad) {
            continue;
        }

        // 4) Polygonal approximation
        double peri = cv::arcLength(c, true);
        std::vector<cv::Point> approxPoly;
        cv::approxPolyDP(c, approxPoly, std::clamp(approx, 0.005, 0.03) * peri, true);
        if (approxPoly.size() < 3) continue;
        if (!isConvexByHull(approxPoly)) continue;

        // 5) Classify
        std::string label = classifyShape(c, approxPoly, minCircularity, aspectTol);

        // 6) Centroid for label placement
        cv::Point2f centroid;
        if (!contourCentroid(c, centroid)) continue;

        Detection d;
        d.approx = std::move(approxPoly);
        d.centroid = centroid;
        d.label = std::move(label);
        out.push_back(std::move(d));
    }

    return out;
}

int main(int argc, char** argv) {
    std::string source = "0";
    if (argc > 1) source = argv[1];

    cv::VideoCapture cap;
    if (source.size() == 1 && std::isdigit(static_cast<unsigned char>(source[0]))) {
        cap.open(std::stoi(source));
    } else {
        cap.open(source);
    }

    if (!cap.isOpened()) {
        std::cerr << "No se pudo abrir la camara o video: " << source << std::endl;
        return 1;
    }

    cv::Mat frame;

    const std::string winMain = "Deteccion de Figuras";
    const std::string winEdges = "Bordes (Canny)";
    cv::namedWindow(winMain, cv::WINDOW_NORMAL);
    cv::namedWindow(winEdges, cv::WINDOW_NORMAL);
    // Make window wider so trackbars are easier to use
    cv::resizeWindow(winEdges, 900, 300);

    // Minimal trackbar: Canny low
    cv::createTrackbar("Canny low", winEdges, nullptr, 255);
    cv::setTrackbarPos("Canny low", winEdges, 60);

    while (true) {
        if (!cap.read(frame) || frame.empty()) break;

        int cannyLow = std::clamp(cv::getTrackbarPos("Canny low", winEdges), 0, 255);
        int cannyHigh = std::min(255, cannyLow * 3);
        int approxPct = 2;
        int iters = 1;
        double minAreaFrac = 0.0005;
        double minCircularity = 0.70;
        double aspectTol = 0.10;
        cv::Mat modernMask;
        auto detections = detectShapes(frame, modernMask, approxPct, iters, cannyLow, cannyHigh,
                                       minAreaFrac, minCircularity, aspectTol);
        for (const auto& d : detections) {
            cv::polylines(frame, d.approx, true, cv::Scalar(0, 255, 0), 2);
            drawLabel(frame, d.label, cv::Point(static_cast<int>(d.centroid.x), static_cast<int>(d.centroid.y)));
        }

        cv::imshow(winMain, frame);
        cv::imshow(winEdges, modernMask);

        int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
    }

    return 0;
}
