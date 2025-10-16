# Leaderboard Webpage

This project is a simple leaderboard webpage that dynamically displays scores from a JSON file. It is built using HTML, CSS, and JavaScript.

## Project Structure

```
leaderboard-webpage
├── src
│   ├── index.html        # Main HTML document for the leaderboard
│   ├── styles.css        # Styles for the leaderboard webpage
│   ├── app.js            # JavaScript code to read data and update the DOM
│   └── data
│       └── sample-data.json  # Sample data for the leaderboard
├── package.json          # npm configuration file
└── README.md             # Project documentation
```

## Getting Started

To set up and run the leaderboard webpage, follow these steps:

1. **Clone the repository**:
   ```
   git clone <repository-url>
   cd leaderboard-webpage
   ```

2. **Install dependencies**:
   ```
   npm install
   ```

3. **Open the `index.html` file** in your web browser to view the leaderboard.

## Usage

The leaderboard will automatically read from the `src/data/sample-data.json` file to display the entries. You can modify the JSON file to update the leaderboard scores and names.

## License

This project is licensed under the MIT License.