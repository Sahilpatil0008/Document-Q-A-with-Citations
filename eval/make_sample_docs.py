"""Generate 3 small fictional PDFs used by the evaluation (eval/questions.json).

All companies, products and numbers are invented, so the model cannot answer
from prior knowledge: a correct answer must come from retrieval.

    python -m eval.make_sample_docs
"""
from pathlib import Path

import pymupdf as fitz

OUT = Path(__file__).parent / "sample_docs"

DOCS = {
    "nimbus_employee_handbook.pdf": [
        # page 1
        """Nimbus Robotics Employee Handbook (2026 edition)

Welcome to Nimbus Robotics. This handbook explains how we work together, what you can expect from the company, and what the company expects from you. It applies to all full-time and part-time employees in every office.

Working hours. Our core collaboration hours are 10:00 to 15:00 local time, Monday to Thursday. Outside core hours you may arrange your day as you prefer, as long as your weekly total is at least 38 hours for full-time staff. Fridays are designated focus days: no internal meetings may be scheduled on Fridays unless there is a production incident.

Remote work. Employees may work remotely up to three days per week after completing their first 60 days. Fully remote arrangements require written approval from a department director. The company provides a one-time home office stipend of 650 euros for equipment such as a desk, chair or monitor.

Probation. New employees have a probation period of four months. During probation the notice period for either side is two weeks. After probation the standard notice period is one month for the employee and two months for the company.""",
        # page 2
        """Leave and time off

Annual leave. Full-time employees receive 27 days of paid annual leave per calendar year, plus public holidays. Leave accrues monthly. Up to 5 unused days may be carried over into the next year, but carried-over days must be used before March 31 or they expire.

Sick leave. Employees must notify their manager before 10:00 on the first day of illness. A doctor's certificate is required from the fourth consecutive day of absence. Paid sick leave is provided for up to 30 working days per year.

Parental leave. Nimbus offers 20 weeks of fully paid parental leave to all parents, regardless of gender, available within the first 18 months after the birth or adoption of a child. Parental leave may be split into at most three blocks.

Volunteering. Every employee may take 2 paid volunteering days per year to support a registered charity. Volunteering days must be requested through the HR portal at least one week in advance.

Sabbatical. After 5 years of continuous employment, employees may take an unpaid sabbatical of up to 3 months. Requests must be submitted at least 6 months before the planned start date.""",
        # page 3
        """Expenses and business travel

Booking. All business travel must be booked through the company travel portal, TravelDesk. Bookings made outside TravelDesk are reimbursed only with prior written approval from your manager.

Flights. Economy class is the standard for all flights. Premium economy is allowed for flights longer than 6 hours. Business class is never reimbursed unless approved by the CFO.

Trains. For train journeys under 4 hours, employees should prefer trains over flights. First-class train tickets are allowed for journeys longer than 2 hours.

Hotels. The nightly hotel limit is 160 euros in most cities and 220 euros in London, Paris, Zurich and New York.

Meals. The daily meal allowance during business travel is 55 euros. Alcohol is not reimbursed.

Submitting expenses. Expense reports must be submitted within 30 days of the expense date, with an itemized receipt for every item above 25 euros. Reports are approved by your manager and paid with the next monthly salary run.""",
        # page 4
        """Information security and IT

Passwords. Every account must use a password of at least 14 characters, stored in the company password manager, VaultKey. Passwords must never be reused across services.

Multi-factor authentication. MFA is mandatory for email, source code repositories and the HR portal. Hardware security keys are issued to all engineers and to anyone with production access.

Laptops. Company laptops are replaced every 3 years. Laptops must be locked whenever unattended and full-disk encryption must remain enabled.

Reporting incidents. If you suspect a phishing email, a lost device, or any security incident, report it immediately to the security team at the internal channel #sec-help or by calling the security hotline at extension 4040. Lost devices must be reported within 1 hour of discovering the loss.

Training. All employees must complete the security awareness training within their first 14 days and repeat it every 12 months.""",
    ],
    "aquaflow_x200_manual.pdf": [
        """AquaFlow X200 Water Purifier - User Manual

Thank you for choosing the AquaFlow X200, a countertop reverse-osmosis water purifier designed for households of up to six people.

Technical specifications:
- Purification stages: 5 (sediment, carbon block, reverse osmosis membrane, remineralization, UV-C LED)
- Output: up to 1.2 liters per minute
- Storage tank: 4.5 liters
- Input water pressure: 1.0 to 4.0 bar
- Input water temperature: 5 to 38 degrees Celsius
- Power consumption: 36 W in operation, 0.5 W in standby
- Dimensions: 42 cm high, 23 cm wide, 38 cm deep
- Weight (empty): 9.8 kg

The UV-C LED stage sterilizes water inside the storage tank every 2 hours, even when no water is drawn.""",
        """Installation

Choose a location. Place the X200 on a flat, stable surface within 1.5 meters of the cold water supply and a power outlet. Do not install the unit in direct sunlight or where temperatures can drop below 4 degrees Celsius.

Connect the water supply. Turn off the cold water supply. Attach the included 3-way valve to the cold water line, then connect the blue inlet hose. Connect the red drain hose to the drain clamp under the sink.

First start. Plug in the unit and open the water supply. On first use the X200 runs an automatic flush cycle that takes 15 minutes. Discard the first two full tanks of water after installation.

Child lock. Hot and ambient water are dispensed freely. To unlock the child lock for continuous dispensing, press and hold the lock button for 3 seconds until the indicator turns green.""",
        """Maintenance

Filter replacement schedule:
- Sediment filter (F1): replace every 6 months
- Carbon block filter (F2): replace every 6 months
- Reverse osmosis membrane (F3): replace every 24 months
- Remineralization cartridge (F4): replace every 12 months

The display shows a filter icon 14 days before a filter reaches its replacement date. To reset the filter counter after replacement, hold the F button and the power button together for 5 seconds.

Cleaning. Wipe the exterior with a soft damp cloth. Clean the drip tray every week. Descale the dispensing nozzle once every 3 months with diluted citric acid (10 grams per liter).

Holidays. If the unit will not be used for more than 7 days, close the water supply and unplug it. After returning, run a manual flush by holding the flush button for 10 seconds.""",
        """Troubleshooting and error codes

E1 - Low input pressure. Check that the water supply valve is fully open. Input pressure must be at least 1.0 bar.

E2 - Leak detected. The leak sensor in the base has detected water. Unplug the unit immediately, close the water supply and dry the base. Contact service if the error returns.

E3 - Filter expired. One or more filters have passed their replacement date. Replace the filter shown on the display and reset the counter.

E4 - UV-C LED fault. The sterilization LED is not working. The unit continues to dispense water, but you should contact service within 7 days.

E5 - Tank overfill. The float switch may be stuck. Turn the unit off for 30 seconds and restart.

If the water tastes salty or the TDS indicator stays above 50 ppm, the reverse osmosis membrane may need replacement.""",
        """Warranty and service

The AquaFlow X200 includes a 3-year limited warranty on the main unit and a 1-year warranty on the UV-C LED module, starting from the date of purchase. Filters are consumables and are not covered by the warranty.

The warranty is void if non-original filters are used, if the unit is opened by anyone other than an authorized technician, or if the unit is connected to a hot water supply.

To register your product and extend the main unit warranty to 5 years, register online within 30 days of purchase at the AquaFlow customer portal.

Customer service is available Monday to Saturday, 8:00 to 20:00, by phone at 0800 555 0142.""",
    ],
    "greenfield_annual_report_2025.pdf": [
        """Greenfield Cooperative Bank - Annual Report 2025

Letter from the CEO, Maria Okonkwo

2025 was a year of steady, responsible growth for Greenfield Cooperative Bank. Our membership grew to 412,000 members, an increase of 9 percent from the previous year. We opened 4 new branches, all in rural communities that had lost access to banking services, bringing our total to 61 branches.

We continued to invest in our digital services. 74 percent of our members now use the Greenfield mobile app at least once a month, and the app's average rating reached 4.7 out of 5.

Our purpose remains unchanged: to finance the local economy and the transition to a low-carbon future, and to return value to our members rather than to outside shareholders.""",
        """Financial highlights

Total assets reached 18.6 billion euros at the end of 2025, up from 17.1 billion euros in 2024. Net profit was 142 million euros, compared with 118 million euros in 2024.

The common equity tier 1 (CET1) ratio stood at 16.8 percent, well above regulatory requirements. The cost-to-income ratio improved to 58 percent from 61 percent.

Loans to small and medium-sized enterprises grew by 12 percent to 5.3 billion euros. Mortgage lending grew by 6 percent. The non-performing loan ratio was 1.9 percent.

The board will propose a member dividend of 4.5 percent on member shares at the annual general meeting on May 14, 2026.""",
        """Sustainability

Greenfield's green loan portfolio, which finances renewable energy, energy-efficient housing and sustainable agriculture, grew to 3.9 billion euros, representing 27 percent of all loans.

Financed emissions fell by 14 percent compared with our 2021 baseline. Our target is a 50 percent reduction in financed emissions by 2030 and net zero by 2045.

All 61 branches now run on 100 percent renewable electricity. In 2025 we installed solar panels on 22 branch roofs.

Greenfield employees completed 9,800 hours of volunteering in local communities, and the Greenfield Foundation donated 3.2 million euros to education and climate projects.""",
    ],
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, pages in DOCS.items():
        doc = fitz.open()
        for text in pages:
            page = doc.new_page()  # A4-ish default
            rect = fitz.Rect(50, 50, page.rect.width - 50, page.rect.height - 50)
            page.insert_textbox(rect, text, fontsize=10.5, fontname="helv")
        doc.save(OUT / name)
        print(f"wrote {OUT / name} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
