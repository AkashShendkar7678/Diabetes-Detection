(function () {
    "use strict";

    // Demo sample profiles verified against the trained model
    var PRESETS = {
        low: {
            pregnancies: "2",
            glucose: "110",
            blood_pressure: "70",
            skin_thickness: "22",
            insulin: "85",
            bmi: "24.5",
            diabetes_pedigree: "0.30",
            age: "28",
        },
        high: {
            pregnancies: "6",
            glucose: "178",
            blood_pressure: "82",
            skin_thickness: "34",
            insulin: "210",
            bmi: "36.8",
            diabetes_pedigree: "0.92",
            age: "48",
        },
    };

    function updateRangeNote(input) {
        var note = document.querySelector('[data-note-for="' + input.name + '"]');
        if (!note) return;

        var raw = input.value.trim();
        if (raw === "") {
            note.hidden = true;
            return;
        }

        var num = Number(raw);
        var min = Number(input.dataset.typicalMin);
        var max = Number(input.dataset.typicalMax);

        if (Number.isFinite(num) && num >= 0 && (num < min || num > max)) {
            note.textContent = "Outside dataset range (" + input.dataset.rangeLabel + ")";
            note.hidden = false;
        } else {
            note.hidden = true;
        }
    }

    // Wire up live range hints
    var numericInputs = document.querySelectorAll('#predictionForm input[type="number"]');
    numericInputs.forEach(function (input) {
        input.addEventListener("input", function () {
            updateRangeNote(input);
        });
        updateRangeNote(input);
    });

    // Wire up sample preset buttons
    document.querySelectorAll("[data-preset]").forEach(function (btn) {
        btn.addEventListener("click", function () {
            var profile = PRESETS[btn.dataset.preset];
            if (!profile) return;
            Object.keys(profile).forEach(function (key) {
                var input = document.getElementById(key);
                if (input) {
                    input.value = profile[key];
                    updateRangeNote(input);
                }
            });
            var firstInput = document.getElementById("glucose");
            if (firstInput) firstInput.focus();
        });
    });

    // Accessible click/tap tooltip toggle
    var tooltipButtons = document.querySelectorAll(".tooltip-btn");
    function closeAllTooltips(except) {
        tooltipButtons.forEach(function (btn) {
            if (btn !== except) {
                btn.classList.remove("is-open");
                btn.setAttribute("aria-expanded", "false");
            }
        });
    }

    tooltipButtons.forEach(function (btn) {
        btn.addEventListener("click", function (event) {
            event.stopPropagation();
            var isOpen = btn.classList.contains("is-open");
            closeAllTooltips(btn);
            btn.classList.toggle("is-open", !isOpen);
            btn.setAttribute("aria-expanded", String(!isOpen));
        });
    });

    document.addEventListener("click", function () {
        closeAllTooltips(null);
    });

    // BMI Calculator helper
    var bmiToggle = document.getElementById("bmiCalcToggle");
    var bmiPanel = document.getElementById("bmiCalcPanel");
    var bmiHeight = document.getElementById("bmiHeight");
    var bmiWeight = document.getElementById("bmiWeight");
    var bmiOutput = document.getElementById("bmiCalcOutput");
    var applyBmiBtn = document.getElementById("applyBmiBtn");
    var bmiField = document.getElementById("bmi");
    var computedBmi = null;

    function getBmiCategory(bmi) {
        if (bmi < 18.5) return "Underweight";
        if (bmi < 25) return "Normal";
        if (bmi < 30) return "Overweight";
        return "Obese";
    }

    function updateBmiCalc() {
        var h = Number(bmiHeight.value);
        var w = Number(bmiWeight.value);
        if (h > 0 && w > 0) {
            var meters = h / 100;
            computedBmi = Number((w / (meters * meters)).toFixed(1));
            bmiOutput.textContent = "BMI: " + computedBmi + " (" + getBmiCategory(computedBmi) + ")";
            applyBmiBtn.disabled = false;
        } else {
            computedBmi = null;
            bmiOutput.textContent = "Enter height & weight";
            applyBmiBtn.disabled = true;
        }
    }

    if (bmiToggle && bmiPanel) {
        bmiToggle.addEventListener("click", function () {
            var willOpen = bmiPanel.hidden;
            bmiPanel.hidden = !willOpen;
            bmiToggle.setAttribute("aria-expanded", String(willOpen));
            if (willOpen && bmiHeight) {
                bmiHeight.focus();
            }
        });

        bmiHeight.addEventListener("input", updateBmiCalc);
        bmiWeight.addEventListener("input", updateBmiCalc);

        applyBmiBtn.addEventListener("click", function () {
            if (computedBmi !== null && bmiField) {
                bmiField.value = String(computedBmi);
                updateRangeNote(bmiField);
                bmiPanel.hidden = true;
                bmiToggle.setAttribute("aria-expanded", "false");
                bmiField.focus();
            }
        });
    }

    // Result Modal Popup behavior
    var modal = document.getElementById("resultModal");
    if (modal) {
        var closeBtn = document.getElementById("closeModalBtn");
        var doneBtn = document.getElementById("modalDoneBtn");
        var printBtn = document.getElementById("printResultBtn");
        var gaugeProgress = modal.querySelector(".gauge-progress");

        document.body.classList.add("modal-open");

        // Animate radial gauge smoothly from empty to target
        if (gaugeProgress) {
            var circumference = Number(gaugeProgress.dataset.circumference);
            var targetOffset = Number(gaugeProgress.dataset.targetOffset);
            gaugeProgress.style.strokeDashoffset = String(circumference);
            requestAnimationFrame(function () {
                requestAnimationFrame(function () {
                    gaugeProgress.style.strokeDashoffset = String(targetOffset);
                });
            });
        }

        function closeModal() {
            modal.classList.add("is-closing");
            document.body.classList.remove("modal-open");
            setTimeout(function () {
                modal.remove();
            }, 180);
        }

        if (closeBtn) closeBtn.addEventListener("click", closeModal);
        if (doneBtn) {
            doneBtn.addEventListener("click", closeModal);
            doneBtn.focus();
        }
        if (printBtn) {
            printBtn.addEventListener("click", function () {
                window.print();
            });
        }

        modal.addEventListener("click", function (event) {
            if (event.target === modal) {
                closeModal();
            }
        });

        document.addEventListener("keydown", function (event) {
            if (event.key === "Escape") {
                closeAllTooltips(null);
                if (document.body.contains(modal)) {
                    closeModal();
                }
            }
        });
    } else {
        document.addEventListener("keydown", function (event) {
            if (event.key === "Escape") {
                closeAllTooltips(null);
            }
        });
    }
})();
