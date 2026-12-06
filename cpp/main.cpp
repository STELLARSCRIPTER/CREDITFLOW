#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <random>
#include <iomanip>

using namespace std;

struct Loan {
    int id;
    string vintage;
    string grade;
    int term_months;
    double funded_amnt;
    double int_rate;
    string actual_event;
    int actual_months;
};

struct Hazard {
    double h_default;
    double h_prepaid;
    double h_prepaid_early;
};

// Helper to read CSV rows
vector<string> split(const string& s, char delim) {
    vector<string> elems;
    stringstream ss(s);
    string item;
    while (getline(ss, item, delim)) {
        elems.push_back(item);
    }
    return elems;
}

int main() {
    cout << "Starting CREDITFLOW C++ Backtester..." << endl;

    // 1. Load Hazards into a map: key = "grade_term_month"
    map<string, Hazard> hazard_map;
    ifstream h_file("hazards_2015.csv");
    string line;
    getline(h_file, line); // skip header
    while (getline(h_file, line)) {
        auto cols = split(line, ',');
        if (cols.size() < 6) continue;
        string key = cols[1] + "_" + cols[2] + "_" + cols[3]; // grade_term_month
        hazard_map[key] = {stod(cols[5]), stod(cols[6]), stod(cols[7])};
    }
    cout << "Loaded " << hazard_map.size() << " hazard cohorts." << endl;

    // 2. Load Loans
    vector<Loan> loans;
    ifstream l_file("actuals_2015.csv");
    getline(l_file, line); // skip header
    while (getline(l_file, line)) {
        auto cols = split(line, ',');
        if (cols.size() < 8) continue;
        loans.push_back({
            stoi(cols[0]), cols[1], cols[2], stoi(cols[3]),
            stod(cols[4]), stod(cols[5]), cols[6], stoi(cols[7])
        });
    }
    cout << "Loaded " << loans.size() << " loans for backtesting." << endl;

        // 3. Backtest: Simulate each loan based on hazards
    double expected_defaults = 0.0;
    double expected_prepays = 0.0;
    int actual_defaults = 0;
    int actual_prepays = 0;
    double total_predicted_loss = 0.0;
    double total_actual_loss = 0.0;

    for (const auto& loan : loans) {
        double survival_prob = 1.0;
        double prob_default = 0.0;
        double prob_prepay = 0.0;

        for (int m = 1; m <= loan.term_months; ++m) {
            string key = loan.grade + "_" + to_string(loan.term_months) + "_" + to_string(m);
            if (hazard_map.find(key) != hazard_map.end()) {
                Hazard h = hazard_map[key];
                double p_exit_def = survival_prob * h.h_default;
                double p_exit_pre = survival_prob * h.h_prepaid;
                
                prob_default += p_exit_def;
                prob_prepay += p_exit_pre;
                
                survival_prob *= (1.0 - h.h_default - h.h_prepaid - h.h_prepaid_early);
            }
        }

        // Aggregate expected outcomes (probability-weighted)
        expected_defaults += prob_default;
        expected_prepays += prob_prepay;

        // Track actuals
        if (loan.actual_event == "default") {
            actual_defaults++;
            total_actual_loss += loan.funded_amnt * 0.9011;
        } else if (loan.actual_event == "prepaid" || loan.actual_event == "prepaid_early") {
            actual_prepays++;
        }

        total_predicted_loss += prob_default * loan.funded_amnt * 0.9011;
    }

    // 4. Output Results
    cout << "\n--- BACKTEST RESULTS ---" << endl;
    cout << fixed << setprecision(2);
    cout << "Actual Defaults:       " << actual_defaults << " (" << (100.0*actual_defaults/loans.size()) << "%)" << endl;
    cout << "Predicted Defaults:    " << expected_defaults << " (" << (100.0*expected_defaults/loans.size()) << "%)" << endl;
    cout << "Actual Prepayments:    " << actual_prepays << " (" << (100.0*actual_prepays/loans.size()) << "%)" << endl;
    cout << "Predicted Prepayments: " << expected_prepays << " (" << (100.0*expected_prepays/loans.size()) << "%)" << endl;
    cout << "\nActual Loss:    $" << total_actual_loss << endl;
    cout << "Predicted Loss: $" << total_predicted_loss << endl;

    return 0;
}