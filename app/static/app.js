const $ = (id) => document.getElementById(id);

const RESULTS = {
  signs_found: {
    style: "refer",
    sign: "!",
    title: "Refer to an ophthalmologist",
    text: "The model found possible signs of diabetic retinopathy that need a specialist.",
  },
  still_bad_quality: {
    style: "refer",
    sign: "!",
    title: "Refer to an ophthalmologist",
    text: "The second photo is also not clear enough. A specialist should examine this eye.",
  },
  bad_quality: {
    style: "retake",
    sign: "↻",
    title: "Retake the photo",
    text: "The photo is not clear enough for a decision. Take one more photo of the same eye.",
  },
  no_signs_found: {
    style: "no-referral",
    sign: "i",
    title: "No referral based on this photo",
    text: "The model did not find signs that need a referral.",
    warning: "This does not mean that the eye is healthy. The model can miss the disease. Refer the patient if there are complaints or doubts.",
  },
};

const PROBLEMS = {
  bad_focus: ["The photo is out of focus", "Clean the lens, ask the patient to look at the target and focus again."],
  bad_illumination: ["The light is uneven or too weak", "Darken the room, center the camera on the pupil and adjust the flash."],
  bad_field: ["Part of the retina is missing", "Ask the patient to look straight at the target and center the retina in the frame."],
  bad_artifacts: ["There are spots or reflections", "Clean the lens, ask the patient to blink and change the angle a little."],
};

const ERRORS = {
  not_an_image: "This file could not be opened. Use a JPEG or PNG photo.",
  not_fundus: "This does not look like a retinal photo. Check the file.",
  too_large: "The photo is too large. The limit is 15 MB.",
  too_small: "The photo is too small. Use the original photo from the camera.",
  unknown_camera: "This camera is not supported.",
};

const VIEWS = {
  photo: "Choose Outline or Color to see which area influenced the answer most.",
  outline: "The line shows the area with the strongest influence. This is not an exact map of the disease.",
  color: "Brighter blue means stronger influence. This is not an exact map of the disease.",
};

let photo = null;
let attempt = 1;
let nextAttempt = 1;
let maps = null;

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function chosenCamera() {
  return document.querySelector("input[name=camera]:checked")?.value;
}

function updateButton() {
  $("check").disabled = !photo || !chosenCamera();
}

function openPage(id) {
  $("start").hidden = id !== "start";
  $("result").hidden = id !== "result";
  scrollTo(0, 0);
}

function setPhoto(file) {
  if ($("preview").src) URL.revokeObjectURL($("preview").src);
  photo = file;
  $("preview").hidden = !file;
  if (file) $("preview").src = URL.createObjectURL(file);
  else $("preview").removeAttribute("src");
  $("lens").hidden = !!file;
  $("file-name").textContent = file ? `${file.name}, click to change` : "JPEG or PNG, up to 15 MB";
  $("photo").value = "";
  showError("");
  updateButton();
}

function setAttempt(number) {
  attempt = number;
  $("cameras").disabled = number > 1;
  $("restart").hidden = number === 1;
  $("photo-title").textContent = number > 1 ? "Add the second photo of the same eye" : "Check a retinal photo for diabetic retinopathy";
  $("intro").hidden = number > 1;
}

function startAttempt(number) {
  setAttempt(number);
  setPhoto(null);
  openPage("start");
  $("photo").focus({ preventScroll: true });
}

function showView(name) {
  $("checked").src = name === "photo" ? $("preview").src : `data:image/jpeg;base64,${maps[name]}`;
  $("checked").alt = name === "photo" ? "Checked photo" : "Checked photo with a map of the model";
  $("look-text").textContent = VIEWS[name];
  for (const button of $("views").children) button.setAttribute("aria-pressed", button.dataset.view === name);
}

function showResult(answer) {
  const { reason, problem } = answer;
  const result = RESULTS[reason];
  $("result").className = `device ${result.style}`;
  $("sign").textContent = result.sign;
  $("title").textContent = result.title;
  $("text").textContent = result.text;

  const isRetake = reason === "bad_quality";
  $("advice").hidden = !isRetake;
  if (isRetake) [$("problem").textContent, $("tip").textContent] = PROBLEMS[problem];

  $("warning").textContent = result.warning ?? "";
  $("warning").hidden = !result.warning;
  $("again").textContent = isRetake ? "Add the second photo" : "Check another eye";
  maps = answer.maps;
  $("look").hidden = !maps;
  showView("photo");
  $("checked-camera").textContent = document.querySelector("input[name=camera]:checked").parentElement.textContent;
  nextAttempt = isRetake ? 2 : 1;

  history.pushState(null, "", "#result");
  openPage("result");
  $("result").focus({ preventScroll: true });
}

async function checkPhoto(event) {
  event.preventDefault();
  const data = new FormData();
  data.append("photo", photo);
  data.append("camera", chosenCamera());
  data.append("attempt", attempt);

  showError("");
  $("form").inert = true;
  $("check").textContent = "Checking...";
  try {
    const response = await fetch("/api/screen", { method: "POST", body: data });
    const answer = await response.json();
    if (response.ok) showResult(answer);
    else showError(ERRORS[answer.detail] ?? "The photo could not be checked. Try again.");
  } catch {
    showError("The photo could not be checked. Make sure the server is running and try again.");
  } finally {
    $("form").inert = false;
    $("check").textContent = "Check photo";
  }
}

async function loadCameras() {
  try {
    const response = await fetch("/api/cameras");
    if (!response.ok) throw new Error();
    for (const [key, name] of Object.entries(await response.json())) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = "camera";
      input.value = key;
      label.append(input, name);
      $("cameras").append(label);
    }
  } catch {
    showError("The list of cameras could not be loaded. Start the server and reload the page.");
  }
}

$("form").addEventListener("submit", checkPhoto);
$("restart").addEventListener("click", () => startAttempt(1));
$("views").addEventListener("click", (event) => {
  if (event.target.dataset.view) showView(event.target.dataset.view);
});
$("again").addEventListener("click", () => history.back());
window.addEventListener("popstate", () => {
  if (!$("result").hidden) startAttempt(nextAttempt);
});
$("cameras").addEventListener("change", updateButton);
$("photo").addEventListener("change", (event) => {
  if (event.target.files[0]) setPhoto(event.target.files[0]);
});
$("preview").addEventListener("error", () => {
  $("preview").hidden = true;
  $("lens").hidden = false;
});
$("drop").addEventListener("dragover", (event) => event.preventDefault());
$("drop").addEventListener("drop", (event) => {
  event.preventDefault();
  if (event.dataTransfer.files[0]) setPhoto(event.dataTransfer.files[0]);
});

history.replaceState(null, "", location.pathname);
loadCameras();
