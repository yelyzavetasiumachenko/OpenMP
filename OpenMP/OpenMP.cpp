#include <iostream>

#include <iostream>
#include <omp.h>
#include <climits>

using namespace std;

// Розміри двовимірного масиву
const int ROWS = 15000;
const int COLS = 15000;

// Використовуємо динамічне виділення пам'яті, щоб уникнути переповнення стеку
int** arr;

void init_arr();
void calc_total_sum(int num_threads);
void calc_min_row_sum(int num_threads);

int main() {
    cout << "Initializing array..." << endl;
    init_arr();
    cout << "Array initialized. Starting calculations." << endl << endl;

    // Дозволяємо вкладений паралелізм
    omp_set_nested(1);
    double t_start = omp_get_wtime();

#pragma omp parallel sections
    {
#pragma omp section
        {
            // Запускаємо розрахунок суми рядка з мінімальною сумою для різної кількості потоків
            int threads_min[] = { 1, 2, 4, 8, 16 };
            for (int t : threads_min) {
                calc_min_row_sum(t);
            }
        }

#pragma omp section
        {
            // Запускаємо розрахунок загальної суми для різної кількості потоків
            int threads_sum[] = { 1, 2, 4, 8, 16 };
            for (int t : threads_sum) {
                calc_total_sum(t);
            }
        }
    }

    double t_end = omp_get_wtime();
    cout << endl << "Total execution time - " << t_end - t_start << " seconds" << endl;

    // Звільнення пам'яті
    for (int i = 0; i < ROWS; i++) {
        delete[] arr[i];
    }
    delete[] arr;

    return 0;
}

void init_arr() {
    arr = new int* [ROWS];
    for (int i = 0; i < ROWS; i++) {
        arr[i] = new int[COLS];
        for (int j = 0; j < COLS; j++) {
            // Заповнюємо масив значеннями
            arr[i][j] = 2;
        }
    }

    // Робимо один рядок (посередині) з гарантовано мінімальною сумою
    for (int j = 0; j < COLS; j++) {
        arr[ROWS / 2][j] = -5;
    }
}

// Функція 1: Знаходження загальної суми елементів двовимірного масиву
void calc_total_sum(int num_threads) {
    long long total_sum = 0;
    double t1 = omp_get_wtime();

    // Використовуємо collapse(2) для об'єднання двох циклів в один загальний простір ітерацій
    // Це забезпечує краще балансування навантаження для багатовимірних масивів
#pragma omp parallel for reduction(+:total_sum) num_threads(num_threads) collapse(2)
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            total_sum += arr[i][j];
        }
    }

    double t2 = omp_get_wtime();
    cout << "[SUM] " << num_threads << " streams: sum = " << total_sum
        << " (Time: " << t2 - t1 << " sec)" << endl;
}

// Функція 2: Знаходження номера рядка з мінімальною сумою та її значення
void calc_min_row_sum(int num_threads) {
    long long global_min_sum = LLONG_MAX;
    int global_min_row = -1;
    double t1 = omp_get_wtime();

#pragma omp parallel num_threads(num_threads)
    {
        // Локальні змінні для кожного потоку, щоб уникнути гонки даних
        // та частих блокувань (critical sections) в середині циклу
        long long local_min_sum = LLONG_MAX;
        int local_min_row = -1;

        // Паралелимо лише зовнішній цикл по рядках
#pragma omp for
        for (int i = 0; i < ROWS; i++) {
            long long current_row_sum = 0;

            // Внутрішній цикл проходить послідовно
            for (int j = 0; j < COLS; j++) {
                current_row_sum += arr[i][j];
            }

            if (current_row_sum < local_min_sum) {
                local_min_sum = current_row_sum;
                local_min_row = i;
            }
        }

        // Критична секція виконується лише один раз для кожного потоку в самому кінці
#pragma omp critical
        {
            if (local_min_sum < global_min_sum) {
                global_min_sum = local_min_sum;
                global_min_row = local_min_row;
            }
        }
    }

    double t2 = omp_get_wtime();
    cout << "[MIN] " << num_threads << " streams: min row sum = " << global_min_sum
        << " at row index " << global_min_row << " (Time: " << t2 - t1 << " sec)" << endl;
}
