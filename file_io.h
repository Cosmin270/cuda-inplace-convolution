// =====================================================================================
//  file_io.h - helper code: reading/writing matrices, generating input, verifying output
//
//  This is not part of the algorithm. We read the file in big blocks (instead of using
//  fscanf for every number) because the 10000x10000 file has ~400 MB of text and
//  fscanf would be very slow.
//
//  Input file format ("date.txt"):
//      n m
//      n lines with m integers      <- matrix F
//      k
//      k lines with k integers      <- kernel C
// =====================================================================================
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

const int BUFFER_SIZE = 4 * 1024 * 1024;   // 4 MB


// -------------------------------------------------------------------------------------
//  Reads integers from a text file
// -------------------------------------------------------------------------------------
class FastReader {
public:
    FastReader(const char* path) {
        file = fopen(path, "rb");
        if (file == NULL) {
            printf("Cannot open %s\n", path);
            exit(1);
        }
        buffer = new char[BUFFER_SIZE];
        position = 0;
        length = 0;
    }

    ~FastReader() {
        delete[] buffer;
        fclose(file);
    }

    // Reads the next number from the file. Returns false if there are no more numbers.
    bool readInt(int& value) {
        int c = nextChar();

        // skip spaces and new lines
        while (c != EOF && c != '-' && (c < '0' || c > '9')) {
            c = nextChar();
        }
        if (c == EOF) {
            return false;
        }

        bool negative = false;
        if (c == '-') {
            negative = true;
            c = nextChar();
        }

        value = 0;
        while (c >= '0' && c <= '9') {
            value = value * 10 + (c - '0');
            c = nextChar();
        }

        if (negative) {
            value = -value;
        }
        return true;
    }

private:
    FILE* file;
    char* buffer;
    int position;
    int length;

    // Returns the next character from the file (EOF at the end).
    int nextChar() {
        if (position == length) {
            // the buffer was used up, read the next block from the file
            length = (int)fread(buffer, 1, BUFFER_SIZE, file);
            position = 0;
            if (length == 0) {
                return EOF;
            }
        }
        char c = buffer[position];
        position++;
        return (unsigned char)c;
    }
};


// -------------------------------------------------------------------------------------
//  Writes integers to a text file
// -------------------------------------------------------------------------------------
class FastWriter {
public:
    FastWriter(const char* path) {
        file = fopen(path, "wb");
        if (file == NULL) {
            printf("Cannot create %s\n", path);
            exit(1);
        }
        buffer = new char[BUFFER_SIZE];
        position = 0;
    }

    ~FastWriter() {
        flush();
        delete[] buffer;
        fclose(file);
    }

    void writeChar(char c) {
        if (position == BUFFER_SIZE) {
            flush();
        }
        buffer[position] = c;
        position++;
    }

    void writeInt(int value) {
        if (value < 0) {
            writeChar('-');
            value = -value;
        }

        // take the digits from right to left
        char digits[12];
        int count = 0;
        do {
            digits[count] = (char)('0' + value % 10);
            count++;
            value = value / 10;
        } while (value > 0);

        // write them from left to right
        for (int i = count - 1; i >= 0; i--) {
            writeChar(digits[i]);
        }
    }

private:
    FILE* file;
    char* buffer;
    int position;

    // Writes the buffer to the file.
    void flush() {
        fwrite(buffer, 1, position, file);
        position = 0;
    }
};


// -------------------------------------------------------------------------------------
//  Reading the input file
// -------------------------------------------------------------------------------------
struct InputData {
    int n;
    int m;
    int k;
    int* F;   // the matrix, stored row by row: element (i, j) is F[i * m + j]
    int* C;   // the kernel, k x k, stored row by row
};

void failBadInput(const char* path) {
    printf("Malformed input file %s\n", path);
    exit(1);
}

InputData readInput(const char* path) {
    InputData in;
    FastReader reader(path);

    // first line: the size of the matrix
    if (!reader.readInt(in.n) || !reader.readInt(in.m)) {
        failBadInput(path);
    }
    if (in.n <= 0 || in.m <= 0) {
        failBadInput(path);
    }

    // the matrix F, n rows with m numbers each
    in.F = new int[in.n * in.m];
    for (int i = 0; i < in.n; i++) {
        for (int j = 0; j < in.m; j++) {
            int value;
            if (!reader.readInt(value)) {
                failBadInput(path);
            }
            in.F[i * in.m + j] = value;
        }
    }

    // the size of the kernel
    if (!reader.readInt(in.k) || in.k <= 0) {
        failBadInput(path);
    }

    // the kernel C, k rows with k numbers each
    in.C = new int[in.k * in.k];
    for (int i = 0; i < in.k; i++) {
        for (int j = 0; j < in.k; j++) {
            int value;
            if (!reader.readInt(value)) {
                failBadInput(path);
            }
            in.C[i * in.k + j] = value;
        }
    }

    return in;
}


// -------------------------------------------------------------------------------------
//  Writing the result matrix
// -------------------------------------------------------------------------------------
void writeMatrix(const char* path, const int* F, int n, int m) {
    FastWriter writer(path);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            writer.writeInt(F[i * m + j]);
            if (j < m - 1) {
                writer.writeChar(' ');
            } else {
                writer.writeChar('\n');
            }
        }
    }
}


// -------------------------------------------------------------------------------------
//  Generating a random input file: pixels in [0, 255], kernel values in [-2, 2]
// -------------------------------------------------------------------------------------
void generateInput(int n, int m, int k, const char* path, int seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> randomPixel(0, 255);
    std::uniform_int_distribution<int> randomKernelValue(-2, 2);
    FastWriter writer(path);

    // the size of the matrix
    writer.writeInt(n);
    writer.writeChar(' ');
    writer.writeInt(m);
    writer.writeChar('\n');

    // the matrix
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            writer.writeInt(randomPixel(rng));
            if (j < m - 1) {
                writer.writeChar(' ');
            } else {
                writer.writeChar('\n');
            }
        }
    }

    // the size of the kernel
    writer.writeInt(k);
    writer.writeChar('\n');

    // the kernel
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) {
            writer.writeInt(randomKernelValue(rng));
            if (j < k - 1) {
                writer.writeChar(' ');
            } else {
                writer.writeChar('\n');
            }
        }
    }
}


// -------------------------------------------------------------------------------------
//  Checking that two output files are identical (byte by byte)
//  Returns 0 if they are identical, 1 if they are different.
// -------------------------------------------------------------------------------------
int verifyFiles(const char* pathA, const char* pathB) {
    FILE* a = fopen(pathA, "rb");
    FILE* b = fopen(pathB, "rb");
    if (a == NULL || b == NULL) {
        printf("Cannot open files for verification\n");
        return 2;
    }

    char* bufferA = new char[BUFFER_SIZE];
    char* bufferB = new char[BUFFER_SIZE];
    bool identical = true;

    while (true) {
        size_t lengthA = fread(bufferA, 1, BUFFER_SIZE, a);
        size_t lengthB = fread(bufferB, 1, BUFFER_SIZE, b);

        if (lengthA != lengthB) {
            identical = false;
            break;
        }
        if (memcmp(bufferA, bufferB, lengthA) != 0) {
            identical = false;
            break;
        }
        if (lengthA == 0) {
            break;   // both files ended at the same time
        }
    }

    delete[] bufferA;
    delete[] bufferB;
    fclose(a);
    fclose(b);

    if (identical) {
        printf("VERIFY OK\n");
        return 0;
    } else {
        printf("VERIFY FAILED\n");
        return 1;
    }
}
