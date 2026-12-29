const DB_NAME = "fitting-room";
const DB_VERSION = 1;

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains("kv")) db.createObjectStore("kv");
      if (!db.objectStoreNames.contains("garments")) db.createObjectStore("garments", { keyPath: "id" });
      if (!db.objectStoreNames.contains("looks")) db.createObjectStore("looks", { keyPath: "id" });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function txDone(tx) {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });
}

export async function kvGet(key) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("kv", "readonly");
    const req = tx.objectStore("kv").get(key);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function kvSet(key, value) {
  const db = await openDb();
  const tx = db.transaction("kv", "readwrite");
  tx.objectStore("kv").put(value, key);
  await txDone(tx);
}

export async function listGarments() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("garments", "readonly");
    const req = tx.objectStore("garments").getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

export async function saveGarment(garment) {
  const db = await openDb();
  const tx = db.transaction("garments", "readwrite");
  tx.objectStore("garments").put(garment);
  await txDone(tx);
}

export async function deleteGarment(id) {
  const db = await openDb();
  const tx = db.transaction("garments", "readwrite");
  tx.objectStore("garments").delete(id);
  await txDone(tx);
}

export async function listLooks() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("looks", "readonly");
    const req = tx.objectStore("looks").getAll();
    req.onsuccess = () => resolve((req.result || []).sort((a, b) => b.createdAt - a.createdAt));
    req.onerror = () => reject(req.error);
  });
}

export async function saveLook(look) {
  const db = await openDb();
  const tx = db.transaction("looks", "readwrite");
  tx.objectStore("looks").put(look);
  await txDone(tx);
}

export async function deleteLook(id) {
  const db = await openDb();
  const tx = db.transaction("looks", "readwrite");
  tx.objectStore("looks").delete(id);
  await txDone(tx);
}

export async function clearAll() {
  const db = await openDb();
  const tx = db.transaction(["kv", "garments", "looks"], "readwrite");
  tx.objectStore("kv").clear();
  tx.objectStore("garments").clear();
  tx.objectStore("looks").clear();
  await txDone(tx);
}
