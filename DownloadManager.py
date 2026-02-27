"""
Unified Download Manager for Cloud Detection Project
- Tracks downloaded files to avoid repeats
- Handles all 3 locations systematically
- Works with GPU training setup
"""

import os
import json
import sqlite3
from datetime import datetime
from pathlib import Path
import hashlib

class DownloadTracker:
    """Tracks downloaded files to avoid duplicates"""
    
    def __init__(self, db_path="downloads/download_tracker.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database for tracking"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS downloaded_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT UNIQUE,
                location TEXT,
                date_downloaded TEXT,
                file_hash TEXT,
                order_url TEXT,
                season TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS seasons_downloaded (
                location TEXT,
                season TEXT,
                year INTEGER,
                download_complete BOOLEAN,
                last_updated TEXT,
                PRIMARY KEY (location, season, year)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def get_file_hash(self, filepath):
        """Calculate MD5 hash of file"""
        hasher = hashlib.md5()
        with open(filepath, 'rb') as f:
            buf = f.read()
            hasher.update(buf)
        return hasher.hexdigest()
    
    def is_downloaded(self, filename):
        """Check if file has been downloaded"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT 1 FROM downloaded_files WHERE filename = ?', (filename,))
        result = cursor.fetchone()
        conn.close()
        return result is not None
    
    def add_downloaded_file(self, filename, location, order_url=None, season=None):
        """Mark file as downloaded"""
        filepath = Path(filename)
        if not filepath.exists():
            return False
        
        file_hash = self.get_file_hash(filepath)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT OR IGNORE INTO downloaded_files 
                (filename, location, date_downloaded, file_hash, order_url, season)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (str(filename), location, datetime.now().isoformat(), 
                  file_hash, order_url, season))
            conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"Error tracking file: {e}")
            return False
        finally:
            conn.close()
    
    def mark_season_complete(self, location, season, year):
        """Mark a season/year as completely downloaded for a location"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO seasons_downloaded 
            (location, season, year, download_complete, last_updated)
            VALUES (?, ?, ?, ?, ?)
        ''', (location, season, year, True, datetime.now().isoformat()))
        
        conn.commit()
        conn.close()
    
    def get_season_status(self, location, season, year):
        """Check if a season has been downloaded"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT download_complete FROM seasons_downloaded 
            WHERE location = ? AND season = ? AND year = ?
        ''', (location, season, year))
        
        result = cursor.fetchone()
        conn.close()
        
        return result[0] if result else False
    
    def get_download_stats(self):
        """Get download statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        stats = {}
        
        # Total files per location
        cursor.execute('''
            SELECT location, COUNT(*) FROM downloaded_files GROUP BY location
        ''')
        for location, count in cursor.fetchall():
            stats[location] = {"total_files": count}
        
        # Files by season
        cursor.execute('''
            SELECT location, season, COUNT(*) 
            FROM downloaded_files 
            WHERE season IS NOT NULL 
            GROUP BY location, season
        ''')
        for location, season, count in cursor.fetchall():
            if location not in stats:
                stats[location] = {}
            if "by_season" not in stats[location]:
                stats[location]["by_season"] = {}
            stats[location]["by_season"][season] = count
        
        conn.close()
        return stats

class SeasonDownloader:
    """Download images for specific seasons/locations"""
    
    SEASONS = {
        "spring": {"start": "03-01", "end": "05-31"},
        "summer": {"start": "06-01", "end": "08-31"},
        "fall": {"start": "09-01", "end": "11-30"},
        "winter": {"start": "12-01", "end": "02-28"}
    }
    
    LOCATIONS = {
        "mendenhall": {
            "name": "Mendenhall Glacier, Alaska",
            "coordinates": [[
                [-134.65, 58.38],
                [-134.35, 58.38],
                [-134.35, 58.48],
                [-134.65, 58.48],
                [-134.65, 58.38]
            ]],
            "folder": "mendenhall"
        },
        "mojave": {
            "name": "Mojave Desert, California",
            "coordinates": [[
                [-116.2, 34.9],
                [-115.8, 34.9],
                [-115.8, 35.3],
                [-116.2, 35.3],
                [-116.2, 34.9]
            ]],
            "folder": "mojave"
        },
        "amazon": {
            "name": "Amazon Rainforest, Brazil",
            "coordinates": [[
                [-60.8, -3.2],
                [-60.2, -3.2],
                [-60.2, -2.8],
                [-60.8, -2.8],
                [-60.8, -3.2]
            ]],
            "folder": "amazon"
        }
    }
    
    def __init__(self):
        self.tracker = DownloadTracker()
        self.data_root = Path("../data/planet_images")
        self.data_root.mkdir(parents=True, exist_ok=True)
    
    def get_available_years(self):
        """Get available years for each location based on Planet data availability"""
        # This would typically query Planet API for available years
        # For now, return a reasonable range
        current_year = datetime.now().year
        return list(range(2020, current_year + 1))
    
    def create_season_order(self, location, year, season, cloud_threshold=0.3, max_images=30):
        """Create an order for a specific location, year, and season"""
        from AutoDownload import (
            save_polygon, get_boundry_from_file, validate_and_compare_dates,
            get_filter, get_images_ids, place_order, session
        )
        
        loc_config = self.LOCATIONS[location]
        
        # Generate dates
        season_dates = self.SEASONS[season]
        start_date = f"{year}-{season_dates['start']}"
        end_date = f"{year}-{season_dates['end']}"
        
        print(f"\n📅 Creating order for {loc_config['name']}")
        print(f"   Season: {season} {year} ({start_date} to {end_date})")
        
        # Validate dates
        date_valid, start_date_str, end_date_str = validate_and_compare_dates(start_date, end_date)
        if not date_valid:
            print("❌ Invalid date range")
            return None, 0
        
        # Check if already downloaded
        if self.tracker.get_season_status(location, season, year):
            print(f"✅ Season {season} {year} already downloaded for {location}")
            return None, 0
        
        # Create boundary
        geojson_path = Path(f"geojson/{location}_{season}_{year}.geojson")
        geojson_path.parent.mkdir(exist_ok=True)
        
        save_polygon(loc_config["coordinates"][0], "geojson/", 
                    f"{location}_{season}_{year}")
        
        geojson_geometry = get_boundry_from_file("geojson/", 
                                                f"{location}_{season}_{year}")
        
        if not geojson_geometry:
            print("❌ Failed to create boundary")
            return None, 0
        
        # Search for imagery
        search_filter = get_filter(geojson_geometry, start_date_str, end_date_str, 
                                 cloud_threshold)
        
        images_ids = get_images_ids(search_filter, "PSScene")
        
        print(f"   Found {len(images_ids)} images")
        
        if len(images_ids) == 0:
            print("   ⚠️ No images available")
            return None, 0
        
        # Limit images if needed
        if len(images_ids) > max_images:
            print(f"   Limiting to {max_images} images")
            images_ids = images_ids[:max_images]
        
        # Create order
        order_name = f"cloud_detect_{location}_{season}_{year}"
        
        try:
            order_url = place_order(
                "PSScene", 
                "analytic_8b_sr_udm2",  # Or "visual" for faster download
                images_ids, 
                loc_config["coordinates"],
                session.auth, 
                order_name
            )
            
            # Save to queue
            order_info = {
                "location": location,
                "season": season,
                "year": year,
                "url": order_url,
                "image_count": len(images_ids),
                "created": datetime.now().isoformat()
            }
            
            with open("season_orders.json", "a") as f:
                f.write(json.dumps(order_info) + "\n")
            
            print(f"✅ Order created: {order_url}")
            return order_url, len(images_ids)
            
        except Exception as e:
            print(f"❌ Failed to create order: {e}")
            return None, 0
    
    def download_season_order(self, order_url, location):
        """Download a completed order"""
        from AutoDownload import download_results
        import requests
        
        # Create destination folder
        loc_folder = self.LOCATIONS[location]["folder"]
        dest_folder = self.data_root / loc_folder / "raw"
        dest_folder.mkdir(parents=True, exist_ok=True)
        
        print(f"📥 Downloading to: {dest_folder}")
        
        # Get order results
        try:
            response = requests.get(order_url, auth=session.auth).json()
            
            if response.get('state') != 'success':
                print(f"⚠️ Order not ready. State: {response.get('state')}")
                return False
            
            if '_links' in response and 'results' in response['_links']:
                results = response['_links']['results']
                
                # Filter out already downloaded files
                new_results = []
                for result in results:
                    filename = result['name']
                    filepath = dest_folder / filename
                    
                    if not self.tracker.is_downloaded(filename):
                        new_results.append(result)
                    else:
                        print(f"   Skipping already downloaded: {filename}")
                
                if new_results:
                    print(f"   Downloading {len(new_results)} new files...")
                    download_results(new_results, str(dest_folder))
                    
                    # Track downloaded files
                    for result in new_results:
                        self.tracker.add_downloaded_file(
                            str(dest_folder / result['name']),
                            location,
                            order_url,
                            "unknown"  # Could extract from order_info
                        )
                    
                    print(f"✅ Downloaded {len(new_results)} files")
                    return True
                else:
                    print("✅ All files already downloaded")
                    return True
            else:
                print("❌ No results found in order")
                return False
                
        except Exception as e:
            print(f"❌ Download failed: {e}")
            return False
    
    def download_multiple_seasons(self, seasons_config):
        """
        Download multiple seasons/locations
        
        seasons_config: List of dicts with keys: location, years, seasons
        Example: [
            {"location": "mendenhall", "years": [2023], "seasons": ["summer"]},
            {"location": "mojave", "years": [2023], "seasons": ["summer"]},
            {"location": "amazon", "years": [2023], "seasons": ["summer"]}
        ]
        """
        print("\n🌍 MULTI-LOCATION SEASONAL DOWNLOAD")
        print("="*60)
        
        orders_created = []
        
        for config in seasons_config:
            location = config["location"]
            years = config.get("years", [2023])
            seasons = config.get("seasons", ["summer"])
            
            for year in years:
                for season in seasons:
                    # Check if already downloaded
                    if self.tracker.get_season_status(location, season, year):
                        print(f"✅ {location} {season} {year}: Already downloaded")
                        continue
                    
                    # Create order
                    order_url, image_count = self.create_season_order(
                        location, year, season,
                        cloud_threshold=0.3,
                        max_images=30
                    )
                    
                    if order_url:
                        orders_created.append({
                            "location": location,
                            "season": season,
                            "year": year,
                            "url": order_url,
                            "image_count": image_count
                        })
        
        # Summary
        if orders_created:
            print(f"\n📋 Orders created: {len(orders_created)}")
            total_images = sum(o["image_count"] for o in orders_created)
            print(f"📊 Total images: {total_images}")
            
            # Save order summary
            with open("batch_orders_summary.json", "w") as f:
                json.dump({
                    "created": datetime.now().isoformat(),
                    "orders": orders_created
                }, f, indent=2)
            
            print(f"\n📁 Orders saved to: batch_orders_summary.json")
            print("\n⏳ Wait for orders to complete on Planet dashboard")
            print("   Then run option 2 to download all orders")
        else:
            print("\n📭 No new orders needed - all requested data already downloaded")
    
    def show_download_status(self):
        """Show current download status"""
        print("\n📊 DOWNLOAD STATUS")
        print("="*60)
        
        stats = self.tracker.get_download_stats()
        
        for location, loc_config in self.LOCATIONS.items():
            print(f"\n📍 {loc_config['name']}")
            print(f"   Folder: {loc_config['folder']}")
            
            if location in stats:
                total = stats[location].get("total_files", 0)
                print(f"   Downloaded files: {total}")
                
                if "by_season" in stats[location]:
                    for season, count in stats[location]["by_season"].items():
                        print(f"     • {season}: {count} files")
            else:
                print("   No files downloaded yet")
            
            # Check what's in the folder
            folder_path = self.data_root / loc_config["folder"] / "raw"
            if folder_path.exists():
                tif_files = list(folder_path.glob("*.tif")) + list(folder_path.glob("*.tiff"))
                print(f"   Raw files in folder: {len(tif_files)}")
        
        print(f"\n💾 Database: {self.tracker.db_path}")

def main():
    """Main menu for download manager"""
    downloader = SeasonDownloader()
    
    while True:
        print("\n" + "="*60)
        print("📡 PLANET DOWNLOAD MANAGER")
        print("="*60)
        print("1. 📋 Download Summer 2023 for all 3 locations")
        print("2. 📥 Download completed orders")
        print("3. 🔧 Custom season/year download")
        print("4. 📊 Show download status")
        print("5. 🚪 Exit")
        
        choice = input("\nChoose option (1-5): ").strip()
        
        if choice == "1":
            # Download Summer 2023 for all locations
            seasons_config = [
                {"location": "mendenhall", "years": [2023], "seasons": ["summer"]},
                {"location": "mojave", "years": [2023], "seasons": ["summer"]},
                {"location": "amazon", "years": [2023], "seasons": ["summer"]}
            ]
            downloader.download_multiple_seasons(seasons_config)
        
        elif choice == "2":
            # Download all completed orders from queue
            print("\n📥 Downloading all completed orders...")
            
            # Read orders from queue
            if os.path.exists("season_orders.json"):
                with open("season_orders.json", "r") as f:
                    for line in f:
                        try:
                            order_info = json.loads(line.strip())
                            order_url = order_info.get("url")
                            location = order_info.get("location")
                            
                            if order_url and location:
                                print(f"\n📍 Processing {location}...")
                                downloader.download_season_order(order_url, location)
                        except:
                            continue
            
            print("\n✅ Download complete!")
            downloader.show_download_status()
        
        elif choice == "3":
            # Custom download
            print("\n🔧 CUSTOM DOWNLOAD")
            print("="*40)
            
            # Select location
            print("\nAvailable locations:")
            for i, (loc_key, loc_config) in enumerate(downloader.LOCATIONS.items(), 1):
                print(f"{i}. {loc_config['name']}")
            
            loc_choice = input("\nSelect location (1-3): ").strip()
            try:
                loc_idx = int(loc_choice) - 1
                location = list(downloader.LOCATIONS.keys())[loc_idx]
            except:
                print("Invalid selection")
                continue
            
            # Select year
            available_years = downloader.get_available_years()
            print(f"\nAvailable years: {available_years}")
            year = input("Enter year (e.g., 2023): ").strip()
            if not year.isdigit() or int(year) not in available_years:
                print("Invalid year")
                continue
            
            # Select season
            print("\nAvailable seasons:")
            for i, season in enumerate(downloader.SEASONS.keys(), 1):
                print(f"{i}. {season}")
            
            season_choice = input("\nSelect season (1-4): ").strip()
            try:
                season_idx = int(season_choice) - 1
                season = list(downloader.SEASONS.keys())[season_idx]
            except:
                print("Invalid selection")
                continue
            
            # Download
            seasons_config = [
                {"location": location, "years": [int(year)], "seasons": [season]}
            ]
            downloader.download_multiple_seasons(seasons_config)
        
        elif choice == "4":
            downloader.show_download_status()
        
        elif choice == "5":
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()