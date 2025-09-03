/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Fri Aug 15 20:56:02 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n307, n308, n309, n310, n311, n312, n313, n314, n315, n316, n317,
         n318, n319, n320, n321, n322, n323, n324, n325, n326, n327, n328,
         n329, n330, n331, n332, n333, n334, n335, n336, n337, n338, n339,
         n340, n341, n342, n343, n344, n345, n346, n347, n348, n349, n350,
         n351, n352, n353, n354, n355, n356, n357, n358, n359, n360, n361,
         n362, n363, n364, n365, n366, n367, n368, n369, n370, n371, n372,
         n373, n374, n375, n376, n377, n378, n379, n380, n381, n382, n383,
         n384, n385, n386, n387, n388, n389, n390, n391, n392, n393, n394,
         n395, n396, n397, n398, n399, n400, n401, n402, n403, n404, n405,
         n406, n407, n408, n409, n410, n411, n412, n413, n414, n415, n416,
         n417, n418, n419, n420, n421, n422, n423, n424, n425, n426, n427,
         n428, n429, n430, n431, n432, n433, n434, n435, n436, n437, n438,
         n439, n440, n441, n442, n443, n444, n445, n446, n447, n448, n449,
         n450, n451, n452, n453, n454, n455, n456, n457, n458, n459, n460,
         n461, n462, n463, n464, n465, n466, n467, n468, n469, n470, n471,
         n472, n473, n474, n475, n476, n477, n478, n479, n480, n481, n482,
         n483, n484, n485, n486, n487, n488, n489, n490, n491, n492, n493,
         n494, n495, n496, n497, n498, n499, n500, n501, n502, n503, n504,
         n505, n506, n507, n508, n509, n510, n511, n512, n513, n514, n515,
         n516, n517, n518, n519, n520, n521, n522, n523, n524, n525, n526,
         n527, n528, n529, n530, n531, n532, n533, n534, n535, n536, n537,
         n538, n539, n540, n541, n542, n543, n544, n545, n546, n547, n548,
         n549, n550, n551, n552, n553, n554, n555, n556, n557, n558, n559,
         n560, n561, n562, n563, n564, n565, n566, n567, n568, n569, n570,
         n571, n572, n573, n574, n575, n576, n577, n578, n579, n580, n581,
         n582, n583, n584, n585, n586, n587, n588, n589, n590, n591, n592,
         n593, n594, n595, n596, n597, n598, n599, n600, n601, n602, n603,
         n604, n605, n606, n607, n608, n609, n610, n611, n612, n613, n614,
         n615, n616, n617, n618, n619;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n327), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n326), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n325), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n324), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n323), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n322), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n319), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n318), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n317), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n316), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n314), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n313), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n312), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n337), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n328), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n333), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n332), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n336), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n331), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n311), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n334), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n310), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n330), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n335), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n309), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n329), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n308), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n307), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n338), .CLK(clk), .QN(out[0]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n321), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n320), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n315), .CLK(clk), .QN(w_reg[3]) );
  AOI22xp33_ASAP7_75t_R U341 ( .A1(in_reg[4]), .A2(w_reg[2]), .B1(w_reg[3]), 
        .B2(in_reg[3]), .Y(n497) );
  AOI22xp33_ASAP7_75t_R U342 ( .A1(w_reg[7]), .A2(in_reg[2]), .B1(w_reg[6]), 
        .B2(in_reg[3]), .Y(n385) );
  AOI22xp33_ASAP7_75t_R U343 ( .A1(in_reg[5]), .A2(w_reg[3]), .B1(in_reg[4]), 
        .B2(w_reg[4]), .Y(n432) );
  AOI22xp33_ASAP7_75t_R U344 ( .A1(in_reg[5]), .A2(w_reg[5]), .B1(w_reg[6]), 
        .B2(in_reg[4]), .Y(n376) );
  AOI22xp33_ASAP7_75t_R U345 ( .A1(w_reg[3]), .A2(in_reg[0]), .B1(w_reg[2]), 
        .B2(in_reg[1]), .Y(n353) );
  OAI22xp33_ASAP7_75t_R U346 ( .A1(n578), .A2(n577), .B1(n594), .B2(n576), .Y(
        n579) );
  AOI22xp33_ASAP7_75t_R U347 ( .A1(w_reg[6]), .A2(in_reg[0]), .B1(w_reg[5]), 
        .B2(in_reg[1]), .Y(n501) );
  OAI21xp33_ASAP7_75t_R U348 ( .A1(n373), .A2(n376), .B(n371), .Y(n370) );
  OAI21xp33_ASAP7_75t_R U349 ( .A1(n385), .A2(n383), .B(n382), .Y(n388) );
  OAI21xp33_ASAP7_75t_R U350 ( .A1(n499), .A2(n497), .B(n498), .Y(n496) );
  AOI22xp33_ASAP7_75t_R U351 ( .A1(in_reg[7]), .A2(w_reg[0]), .B1(in_reg[6]), 
        .B2(w_reg[1]), .Y(n449) );
  OAI21xp33_ASAP7_75t_R U352 ( .A1(n434), .A2(n432), .B(n433), .Y(n431) );
  OAI21xp33_ASAP7_75t_R U353 ( .A1(n387), .A2(n385), .B(n386), .Y(n384) );
  OAI21xp33_ASAP7_75t_R U354 ( .A1(n376), .A2(n375), .B(n374), .Y(n396) );
  OAI21xp33_ASAP7_75t_R U355 ( .A1(n442), .A2(n378), .B(n396), .Y(n377) );
  AOI22xp33_ASAP7_75t_R U356 ( .A1(in_reg[4]), .A2(w_reg[0]), .B1(in_reg[3]), 
        .B2(w_reg[1]), .Y(n351) );
  OAI21xp33_ASAP7_75t_R U357 ( .A1(n406), .A2(n405), .B(n392), .Y(n391) );
  AOI22xp33_ASAP7_75t_R U358 ( .A1(w_reg[6]), .A2(in_reg[6]), .B1(in_reg[7]), 
        .B2(w_reg[5]), .Y(n405) );
  OAI21xp33_ASAP7_75t_R U359 ( .A1(n342), .A2(n353), .B(n341), .Y(n340) );
  OAI21xp33_ASAP7_75t_R U360 ( .A1(n574), .A2(n578), .B(n420), .Y(n580) );
  OAI21xp33_ASAP7_75t_R U361 ( .A1(n542), .A2(n613), .B(n543), .Y(n369) );
  OAI21xp33_ASAP7_75t_R U362 ( .A1(n582), .A2(n593), .B(n580), .Y(n565) );
  AOI21xp33_ASAP7_75t_R U363 ( .A1(n606), .A2(n605), .B(n604), .Y(n583) );
  INVxp33_ASAP7_75t_R U364 ( .A(w[3]), .Y(n315) );
  INVxp33_ASAP7_75t_R U365 ( .A(in[0]), .Y(n320) );
  INVxp33_ASAP7_75t_R U366 ( .A(in[1]), .Y(n321) );
  INVxp33_ASAP7_75t_R U367 ( .A(w[7]), .Y(n319) );
  INVxp33_ASAP7_75t_R U368 ( .A(in[7]), .Y(n327) );
  INVxp33_ASAP7_75t_R U369 ( .A(in[6]), .Y(n326) );
  INVxp33_ASAP7_75t_R U370 ( .A(in[5]), .Y(n325) );
  INVxp33_ASAP7_75t_R U371 ( .A(in[4]), .Y(n324) );
  INVxp33_ASAP7_75t_R U372 ( .A(in[3]), .Y(n323) );
  INVxp33_ASAP7_75t_R U373 ( .A(in[2]), .Y(n322) );
  INVxp33_ASAP7_75t_R U374 ( .A(w[4]), .Y(n316) );
  INVxp33_ASAP7_75t_R U375 ( .A(w[6]), .Y(n318) );
  INVxp33_ASAP7_75t_R U376 ( .A(w[5]), .Y(n317) );
  INVxp33_ASAP7_75t_R U377 ( .A(w[0]), .Y(n312) );
  INVxp33_ASAP7_75t_R U378 ( .A(w[2]), .Y(n314) );
  INVxp33_ASAP7_75t_R U379 ( .A(w[1]), .Y(n313) );
  NAND2xp33_ASAP7_75t_R U380 ( .A(w_reg[0]), .B(in_reg[0]), .Y(n338) );
  NAND4xp25_ASAP7_75t_R U381 ( .A(in_reg[1]), .B(w_reg[0]), .C(w_reg[1]), .D(
        in_reg[0]), .Y(n618) );
  NAND2xp33_ASAP7_75t_R U382 ( .A(w_reg[2]), .B(in_reg[0]), .Y(n345) );
  INVxp33_ASAP7_75t_R U383 ( .A(n345), .Y(n339) );
  NAND2xp33_ASAP7_75t_R U384 ( .A(in_reg[1]), .B(w_reg[1]), .Y(n344) );
  NAND2xp33_ASAP7_75t_R U385 ( .A(in_reg[2]), .B(w_reg[0]), .Y(n343) );
  FAx1_ASAP7_75t_R U386 ( .A(n339), .B(n344), .CI(n343), .SN(n617) );
  NOR2xp33_ASAP7_75t_R U387 ( .A(n618), .B(n617), .Y(n616) );
  NAND4xp25_ASAP7_75t_R U388 ( .A(w_reg[3]), .B(w_reg[2]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n352) );
  INVxp33_ASAP7_75t_R U389 ( .A(n352), .Y(n342) );
  INVxp33_ASAP7_75t_R U390 ( .A(in_reg[2]), .Y(n459) );
  INVxp33_ASAP7_75t_R U391 ( .A(w_reg[1]), .Y(n494) );
  NOR2xp33_ASAP7_75t_R U392 ( .A(n459), .B(n494), .Y(n341) );
  OAI31xp33_ASAP7_75t_R U393 ( .A1(n342), .A2(n341), .A3(n353), .B(n340), .Y(
        n348) );
  NAND2xp33_ASAP7_75t_R U394 ( .A(in_reg[3]), .B(w_reg[0]), .Y(n350) );
  MAJIxp5_ASAP7_75t_R U395 ( .A(n345), .B(n344), .C(n343), .Y(n347) );
  FAx1_ASAP7_75t_R U396 ( .A(n348), .B(n350), .CI(n347), .SN(n346) );
  NAND2xp33_ASAP7_75t_R U397 ( .A(n616), .B(n346), .Y(n615) );
  OAI21xp33_ASAP7_75t_R U398 ( .A1(n616), .A2(n346), .B(n615), .Y(n329) );
  INVxp33_ASAP7_75t_R U399 ( .A(n350), .Y(n349) );
  MAJIxp5_ASAP7_75t_R U400 ( .A(n349), .B(n348), .C(n347), .Y(n368) );
  NAND2xp33_ASAP7_75t_R U401 ( .A(w_reg[4]), .B(in_reg[0]), .Y(n357) );
  NAND2xp33_ASAP7_75t_R U402 ( .A(w_reg[3]), .B(in_reg[1]), .Y(n356) );
  NAND2xp33_ASAP7_75t_R U403 ( .A(w_reg[2]), .B(in_reg[2]), .Y(n355) );
  FAx1_ASAP7_75t_R U404 ( .A(n357), .B(n356), .CI(n355), .SN(n364) );
  NAND2xp33_ASAP7_75t_R U405 ( .A(in_reg[4]), .B(w_reg[1]), .Y(n485) );
  NOR2xp33_ASAP7_75t_R U406 ( .A(n485), .B(n350), .Y(n521) );
  NOR2xp33_ASAP7_75t_R U407 ( .A(n521), .B(n351), .Y(n363) );
  OAI31xp33_ASAP7_75t_R U408 ( .A1(n353), .A2(n494), .A3(n459), .B(n352), .Y(
        n362) );
  FAx1_ASAP7_75t_R U409 ( .A(n364), .B(n363), .CI(n362), .SN(n367) );
  NOR2xp33_ASAP7_75t_R U410 ( .A(n368), .B(n367), .Y(n542) );
  NAND2xp33_ASAP7_75t_R U411 ( .A(in_reg[3]), .B(w_reg[2]), .Y(n486) );
  INVxp33_ASAP7_75t_R U412 ( .A(n486), .Y(n354) );
  NAND2xp33_ASAP7_75t_R U413 ( .A(in_reg[5]), .B(w_reg[0]), .Y(n484) );
  FAx1_ASAP7_75t_R U414 ( .A(n354), .B(n485), .CI(n484), .SN(n528) );
  INVxp33_ASAP7_75t_R U415 ( .A(n528), .Y(n366) );
  INVxp33_ASAP7_75t_R U416 ( .A(n521), .Y(n361) );
  MAJIxp5_ASAP7_75t_R U417 ( .A(n357), .B(n356), .C(n355), .Y(n519) );
  NAND4xp25_ASAP7_75t_R U418 ( .A(w_reg[5]), .B(w_reg[4]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n481) );
  AO22x1_ASAP7_75t_R U419 ( .A1(w_reg[5]), .A2(in_reg[0]), .B1(w_reg[4]), .B2(
        in_reg[1]), .Y(n483) );
  NAND2xp33_ASAP7_75t_R U420 ( .A(w_reg[3]), .B(in_reg[2]), .Y(n359) );
  NAND3xp33_ASAP7_75t_R U421 ( .A(n359), .B(n481), .C(n483), .Y(n358) );
  A2O1A1Ixp33_ASAP7_75t_R U422 ( .A1(n481), .A2(n483), .B(n359), .C(n358), .Y(
        n520) );
  INVxp33_ASAP7_75t_R U423 ( .A(n520), .Y(n360) );
  FAx1_ASAP7_75t_R U424 ( .A(n361), .B(n519), .CI(n360), .SN(n527) );
  INVxp33_ASAP7_75t_R U425 ( .A(n527), .Y(n365) );
  MAJIxp5_ASAP7_75t_R U426 ( .A(n364), .B(n363), .C(n362), .Y(n529) );
  FAx1_ASAP7_75t_R U427 ( .A(n366), .B(n365), .CI(n529), .SN(n543) );
  HAxp5_ASAP7_75t_R U428 ( .A(n368), .B(n367), .SN(n614) );
  NOR2xp33_ASAP7_75t_R U429 ( .A(n615), .B(n614), .Y(n613) );
  OAI31xp33_ASAP7_75t_R U430 ( .A1(n542), .A2(n543), .A3(n613), .B(n369), .Y(
        n335) );
  NAND2xp33_ASAP7_75t_R U431 ( .A(w_reg[5]), .B(in_reg[6]), .Y(n395) );
  NAND2xp33_ASAP7_75t_R U432 ( .A(in_reg[5]), .B(w_reg[6]), .Y(n394) );
  NAND2xp33_ASAP7_75t_R U433 ( .A(w_reg[7]), .B(in_reg[4]), .Y(n393) );
  FAx1_ASAP7_75t_R U434 ( .A(n395), .B(n394), .CI(n393), .SN(n398) );
  NAND2xp33_ASAP7_75t_R U435 ( .A(w_reg[5]), .B(in_reg[4]), .Y(n383) );
  NOR2xp33_ASAP7_75t_R U436 ( .A(n394), .B(n383), .Y(n373) );
  NAND2xp33_ASAP7_75t_R U437 ( .A(w_reg[7]), .B(in_reg[3]), .Y(n375) );
  INVxp33_ASAP7_75t_R U438 ( .A(n375), .Y(n371) );
  OAI31xp33_ASAP7_75t_R U439 ( .A1(n373), .A2(n371), .A3(n376), .B(n370), .Y(
        n390) );
  NAND2xp33_ASAP7_75t_R U440 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n372) );
  NAND2xp33_ASAP7_75t_R U441 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n441) );
  NAND2xp33_ASAP7_75t_R U442 ( .A(in_reg[7]), .B(w_reg[2]), .Y(n440) );
  MAJIxp5_ASAP7_75t_R U443 ( .A(n372), .B(n441), .C(n440), .Y(n389) );
  NAND4xp25_ASAP7_75t_R U444 ( .A(w_reg[7]), .B(w_reg[6]), .C(in_reg[3]), .D(
        in_reg[2]), .Y(n382) );
  MAJIxp5_ASAP7_75t_R U445 ( .A(n390), .B(n389), .C(n388), .Y(n397) );
  INVxp33_ASAP7_75t_R U446 ( .A(n372), .Y(n442) );
  INVxp33_ASAP7_75t_R U447 ( .A(n373), .Y(n374) );
  NAND2xp33_ASAP7_75t_R U448 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n378) );
  OAI31xp33_ASAP7_75t_R U449 ( .A1(n442), .A2(n396), .A3(n378), .B(n377), .Y(
        n400) );
  FAx1_ASAP7_75t_R U450 ( .A(n398), .B(n397), .CI(n400), .SN(n379) );
  INVxp33_ASAP7_75t_R U451 ( .A(n379), .Y(n444) );
  INVxp33_ASAP7_75t_R U452 ( .A(in_reg[6]), .Y(n430) );
  INVxp33_ASAP7_75t_R U453 ( .A(w_reg[4]), .Y(n458) );
  NOR2xp33_ASAP7_75t_R U454 ( .A(n430), .B(n458), .Y(n381) );
  NAND4xp25_ASAP7_75t_R U455 ( .A(in_reg[7]), .B(in_reg[6]), .C(w_reg[4]), .D(
        w_reg[3]), .Y(n380) );
  A2O1A1Ixp33_ASAP7_75t_R U456 ( .A1(w_reg[3]), .A2(in_reg[7]), .B(n381), .C(
        n380), .Y(n421) );
  INVxp33_ASAP7_75t_R U457 ( .A(n382), .Y(n387) );
  INVxp33_ASAP7_75t_R U458 ( .A(n383), .Y(n386) );
  OAI31xp33_ASAP7_75t_R U459 ( .A1(n387), .A2(n386), .A3(n385), .B(n384), .Y(
        n460) );
  INVxp33_ASAP7_75t_R U460 ( .A(w_reg[2]), .Y(n429) );
  NAND4xp25_ASAP7_75t_R U461 ( .A(in_reg[5]), .B(in_reg[4]), .C(w_reg[4]), .D(
        w_reg[3]), .Y(n428) );
  OAI31xp33_ASAP7_75t_R U462 ( .A1(n432), .A2(n429), .A3(n430), .B(n428), .Y(
        n463) );
  NAND2xp33_ASAP7_75t_R U463 ( .A(w_reg[6]), .B(in_reg[2]), .Y(n438) );
  NAND2xp33_ASAP7_75t_R U464 ( .A(w_reg[7]), .B(in_reg[1]), .Y(n437) );
  NAND2xp33_ASAP7_75t_R U465 ( .A(w_reg[5]), .B(in_reg[3]), .Y(n436) );
  MAJIxp5_ASAP7_75t_R U466 ( .A(n438), .B(n437), .C(n436), .Y(n462) );
  MAJIxp5_ASAP7_75t_R U467 ( .A(n460), .B(n463), .C(n462), .Y(n423) );
  FAx1_ASAP7_75t_R U468 ( .A(n390), .B(n389), .CI(n388), .SN(n422) );
  MAJx2_ASAP7_75t_R U469 ( .A(n421), .B(n423), .C(n422), .Y(n445) );
  NOR2xp33_ASAP7_75t_R U470 ( .A(n444), .B(n445), .Y(n564) );
  NAND2xp33_ASAP7_75t_R U471 ( .A(w_reg[6]), .B(in_reg[7]), .Y(n408) );
  NOR2xp33_ASAP7_75t_R U472 ( .A(n408), .B(n395), .Y(n406) );
  NAND2xp33_ASAP7_75t_R U473 ( .A(in_reg[5]), .B(w_reg[7]), .Y(n392) );
  OAI31xp33_ASAP7_75t_R U474 ( .A1(n406), .A2(n392), .A3(n405), .B(n391), .Y(
        n404) );
  MAJIxp5_ASAP7_75t_R U475 ( .A(n395), .B(n394), .C(n393), .Y(n402) );
  HAxp5_ASAP7_75t_R U476 ( .A(n404), .B(n402), .SN(n414) );
  OAI211xp5_ASAP7_75t_R U477 ( .A1(n442), .A2(n396), .B(w_reg[4]), .C(
        in_reg[7]), .Y(n415) );
  HAxp5_ASAP7_75t_R U478 ( .A(n414), .B(n415), .SN(n413) );
  INVxp33_ASAP7_75t_R U479 ( .A(n397), .Y(n399) );
  MAJx2_ASAP7_75t_R U480 ( .A(n400), .B(n399), .C(n398), .Y(n412) );
  HAxp5_ASAP7_75t_R U481 ( .A(n413), .B(n412), .SN(n401) );
  INVxp33_ASAP7_75t_R U482 ( .A(n401), .Y(n563) );
  AND2x2_ASAP7_75t_R U483 ( .A(n564), .B(n563), .Y(n582) );
  INVxp33_ASAP7_75t_R U484 ( .A(n402), .Y(n403) );
  NOR2xp33_ASAP7_75t_R U485 ( .A(n404), .B(n403), .Y(n411) );
  INVxp33_ASAP7_75t_R U486 ( .A(n405), .Y(n407) );
  AOI31xp33_ASAP7_75t_R U487 ( .A1(n407), .A2(w_reg[7]), .A3(in_reg[5]), .B(
        n406), .Y(n568) );
  INVxp33_ASAP7_75t_R U488 ( .A(n408), .Y(n409) );
  NAND4xp25_ASAP7_75t_R U489 ( .A(w_reg[7]), .B(w_reg[6]), .C(in_reg[7]), .D(
        in_reg[6]), .Y(n566) );
  A2O1A1Ixp33_ASAP7_75t_R U490 ( .A1(w_reg[7]), .A2(in_reg[6]), .B(n409), .C(
        n566), .Y(n567) );
  XOR2xp5_ASAP7_75t_R U491 ( .A(n568), .B(n567), .Y(n410) );
  AND2x2_ASAP7_75t_R U492 ( .A(n411), .B(n410), .Y(n586) );
  NOR2xp33_ASAP7_75t_R U493 ( .A(n411), .B(n410), .Y(n417) );
  NOR2xp33_ASAP7_75t_R U494 ( .A(n586), .B(n417), .Y(n574) );
  NAND2xp33_ASAP7_75t_R U495 ( .A(n413), .B(n412), .Y(n578) );
  INVxp33_ASAP7_75t_R U496 ( .A(n414), .Y(n416) );
  NOR2xp33_ASAP7_75t_R U497 ( .A(n416), .B(n415), .Y(n419) );
  INVxp33_ASAP7_75t_R U498 ( .A(n417), .Y(n418) );
  NAND2xp33_ASAP7_75t_R U499 ( .A(n419), .B(n418), .Y(n605) );
  OAI211xp5_ASAP7_75t_R U500 ( .A1(n574), .A2(n419), .B(n605), .C(n578), .Y(
        n420) );
  INVxp33_ASAP7_75t_R U501 ( .A(n421), .Y(n425) );
  INVxp33_ASAP7_75t_R U502 ( .A(n422), .Y(n424) );
  FAx1_ASAP7_75t_R U503 ( .A(n425), .B(n424), .CI(n423), .SN(n469) );
  NAND2xp33_ASAP7_75t_R U504 ( .A(in_reg[7]), .B(w_reg[1]), .Y(n447) );
  NAND2xp33_ASAP7_75t_R U505 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n453) );
  NAND2xp33_ASAP7_75t_R U506 ( .A(w_reg[4]), .B(in_reg[3]), .Y(n452) );
  NAND2xp33_ASAP7_75t_R U507 ( .A(in_reg[5]), .B(w_reg[2]), .Y(n451) );
  MAJIxp5_ASAP7_75t_R U508 ( .A(n453), .B(n452), .C(n451), .Y(n446) );
  INVxp33_ASAP7_75t_R U509 ( .A(n446), .Y(n427) );
  AO22x1_ASAP7_75t_R U510 ( .A1(w_reg[7]), .A2(in_reg[0]), .B1(w_reg[6]), .B2(
        in_reg[1]), .Y(n456) );
  NAND4xp25_ASAP7_75t_R U511 ( .A(w_reg[7]), .B(w_reg[6]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n457) );
  INVxp33_ASAP7_75t_R U512 ( .A(n457), .Y(n426) );
  AOI31xp33_ASAP7_75t_R U513 ( .A1(n456), .A2(in_reg[2]), .A3(w_reg[5]), .B(
        n426), .Y(n448) );
  MAJIxp5_ASAP7_75t_R U514 ( .A(n447), .B(n427), .C(n448), .Y(n464) );
  NAND2xp33_ASAP7_75t_R U515 ( .A(in_reg[6]), .B(w_reg[0]), .Y(n523) );
  NOR2xp33_ASAP7_75t_R U516 ( .A(n523), .B(n447), .Y(n450) );
  INVxp33_ASAP7_75t_R U517 ( .A(n450), .Y(n475) );
  INVxp33_ASAP7_75t_R U518 ( .A(n428), .Y(n434) );
  NOR2xp33_ASAP7_75t_R U519 ( .A(n430), .B(n429), .Y(n433) );
  OAI31xp33_ASAP7_75t_R U520 ( .A1(n434), .A2(n433), .A3(n432), .B(n431), .Y(
        n435) );
  INVxp33_ASAP7_75t_R U521 ( .A(n435), .Y(n474) );
  FAx1_ASAP7_75t_R U522 ( .A(n438), .B(n437), .CI(n436), .SN(n439) );
  INVxp33_ASAP7_75t_R U523 ( .A(n439), .Y(n473) );
  MAJIxp5_ASAP7_75t_R U524 ( .A(n475), .B(n474), .C(n473), .Y(n466) );
  FAx1_ASAP7_75t_R U525 ( .A(n442), .B(n441), .CI(n440), .SN(n443) );
  INVxp33_ASAP7_75t_R U526 ( .A(n443), .Y(n467) );
  MAJx2_ASAP7_75t_R U527 ( .A(n464), .B(n466), .C(n467), .Y(n468) );
  NAND2xp33_ASAP7_75t_R U528 ( .A(n469), .B(n468), .Y(n561) );
  HAxp5_ASAP7_75t_R U529 ( .A(n445), .B(n444), .SN(n562) );
  NOR2xp33_ASAP7_75t_R U530 ( .A(n561), .B(n562), .Y(n571) );
  FAx1_ASAP7_75t_R U531 ( .A(n448), .B(n447), .CI(n446), .SN(n476) );
  NOR2xp33_ASAP7_75t_R U532 ( .A(n450), .B(n449), .Y(n514) );
  FAx1_ASAP7_75t_R U533 ( .A(n453), .B(n452), .CI(n451), .SN(n513) );
  NAND2xp33_ASAP7_75t_R U534 ( .A(n514), .B(n513), .Y(n478) );
  NAND2xp33_ASAP7_75t_R U535 ( .A(w_reg[5]), .B(in_reg[2]), .Y(n455) );
  NAND3xp33_ASAP7_75t_R U536 ( .A(n455), .B(n457), .C(n456), .Y(n454) );
  A2O1A1Ixp33_ASAP7_75t_R U537 ( .A1(n457), .A2(n456), .B(n455), .C(n454), .Y(
        n489) );
  INVxp33_ASAP7_75t_R U538 ( .A(in_reg[5]), .Y(n495) );
  NAND4xp25_ASAP7_75t_R U539 ( .A(in_reg[4]), .B(w_reg[3]), .C(in_reg[3]), .D(
        w_reg[2]), .Y(n493) );
  OAI31xp33_ASAP7_75t_R U540 ( .A1(n497), .A2(n494), .A3(n495), .B(n493), .Y(
        n488) );
  NAND4xp25_ASAP7_75t_R U541 ( .A(w_reg[6]), .B(w_reg[5]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n505) );
  OAI31xp33_ASAP7_75t_R U542 ( .A1(n501), .A2(n459), .A3(n458), .B(n505), .Y(
        n491) );
  MAJIxp5_ASAP7_75t_R U543 ( .A(n489), .B(n488), .C(n491), .Y(n477) );
  MAJIxp5_ASAP7_75t_R U544 ( .A(n476), .B(n478), .C(n477), .Y(n472) );
  INVxp33_ASAP7_75t_R U545 ( .A(n460), .Y(n461) );
  FAx1_ASAP7_75t_R U546 ( .A(n463), .B(n462), .CI(n461), .SN(n471) );
  INVxp33_ASAP7_75t_R U547 ( .A(n464), .Y(n465) );
  FAx1_ASAP7_75t_R U548 ( .A(n467), .B(n466), .CI(n465), .SN(n470) );
  MAJIxp5_ASAP7_75t_R U549 ( .A(n472), .B(n471), .C(n470), .Y(n560) );
  HAxp5_ASAP7_75t_R U550 ( .A(n469), .B(n468), .SN(n559) );
  NOR2xp33_ASAP7_75t_R U551 ( .A(n560), .B(n559), .Y(n572) );
  FAx1_ASAP7_75t_R U552 ( .A(n472), .B(n471), .CI(n470), .SN(n554) );
  FAx1_ASAP7_75t_R U553 ( .A(n475), .B(n474), .CI(n473), .SN(n508) );
  INVxp33_ASAP7_75t_R U554 ( .A(n476), .Y(n480) );
  INVxp33_ASAP7_75t_R U555 ( .A(n477), .Y(n479) );
  FAx1_ASAP7_75t_R U556 ( .A(n480), .B(n479), .CI(n478), .SN(n509) );
  INVxp33_ASAP7_75t_R U557 ( .A(n481), .Y(n482) );
  AOI31xp33_ASAP7_75t_R U558 ( .A1(n483), .A2(in_reg[2]), .A3(w_reg[3]), .B(
        n482), .Y(n524) );
  MAJIxp5_ASAP7_75t_R U559 ( .A(n486), .B(n485), .C(n484), .Y(n522) );
  INVxp33_ASAP7_75t_R U560 ( .A(n522), .Y(n487) );
  MAJx2_ASAP7_75t_R U561 ( .A(n523), .B(n524), .C(n487), .Y(n517) );
  INVxp33_ASAP7_75t_R U562 ( .A(n488), .Y(n492) );
  INVxp33_ASAP7_75t_R U563 ( .A(n489), .Y(n490) );
  FAx1_ASAP7_75t_R U564 ( .A(n492), .B(n491), .CI(n490), .SN(n515) );
  INVxp33_ASAP7_75t_R U565 ( .A(n493), .Y(n499) );
  NOR2xp33_ASAP7_75t_R U566 ( .A(n495), .B(n494), .Y(n498) );
  OAI31xp33_ASAP7_75t_R U567 ( .A1(n499), .A2(n498), .A3(n497), .B(n496), .Y(
        n500) );
  INVxp33_ASAP7_75t_R U568 ( .A(n500), .Y(n526) );
  INVxp33_ASAP7_75t_R U569 ( .A(n501), .Y(n504) );
  NAND2xp33_ASAP7_75t_R U570 ( .A(w_reg[4]), .B(in_reg[2]), .Y(n503) );
  NAND3xp33_ASAP7_75t_R U571 ( .A(n503), .B(n505), .C(n504), .Y(n502) );
  A2O1A1Ixp33_ASAP7_75t_R U572 ( .A1(n505), .A2(n504), .B(n503), .C(n502), .Y(
        n506) );
  INVxp33_ASAP7_75t_R U573 ( .A(n506), .Y(n525) );
  NOR2xp33_ASAP7_75t_R U574 ( .A(n526), .B(n525), .Y(n516) );
  INVxp33_ASAP7_75t_R U575 ( .A(n516), .Y(n507) );
  MAJIxp5_ASAP7_75t_R U576 ( .A(n517), .B(n515), .C(n507), .Y(n512) );
  MAJIxp5_ASAP7_75t_R U577 ( .A(n508), .B(n509), .C(n512), .Y(n555) );
  NOR2xp33_ASAP7_75t_R U578 ( .A(n554), .B(n555), .Y(n558) );
  INVxp33_ASAP7_75t_R U579 ( .A(n508), .Y(n511) );
  INVxp33_ASAP7_75t_R U580 ( .A(n509), .Y(n510) );
  FAx1_ASAP7_75t_R U581 ( .A(n512), .B(n511), .CI(n510), .SN(n549) );
  XOR2xp5_ASAP7_75t_R U582 ( .A(n514), .B(n513), .Y(n538) );
  INVxp33_ASAP7_75t_R U583 ( .A(n515), .Y(n518) );
  FAx1_ASAP7_75t_R U584 ( .A(n518), .B(n517), .CI(n516), .SN(n536) );
  MAJIxp5_ASAP7_75t_R U585 ( .A(n521), .B(n520), .C(n519), .Y(n533) );
  FAx1_ASAP7_75t_R U586 ( .A(n524), .B(n523), .CI(n522), .SN(n531) );
  HAxp5_ASAP7_75t_R U587 ( .A(n526), .B(n525), .SN(n530) );
  MAJIxp5_ASAP7_75t_R U588 ( .A(n533), .B(n531), .C(n530), .Y(n535) );
  MAJIxp5_ASAP7_75t_R U589 ( .A(n538), .B(n536), .C(n535), .Y(n550) );
  NOR2xp33_ASAP7_75t_R U590 ( .A(n549), .B(n550), .Y(n553) );
  MAJIxp5_ASAP7_75t_R U591 ( .A(n529), .B(n528), .C(n527), .Y(n541) );
  INVxp33_ASAP7_75t_R U592 ( .A(n530), .Y(n534) );
  INVxp33_ASAP7_75t_R U593 ( .A(n531), .Y(n532) );
  FAx1_ASAP7_75t_R U594 ( .A(n534), .B(n533), .CI(n532), .SN(n540) );
  NAND2xp33_ASAP7_75t_R U595 ( .A(n541), .B(n540), .Y(n546) );
  INVxp33_ASAP7_75t_R U596 ( .A(n535), .Y(n539) );
  INVxp33_ASAP7_75t_R U597 ( .A(n536), .Y(n537) );
  FAx1_ASAP7_75t_R U598 ( .A(n539), .B(n538), .CI(n537), .SN(n547) );
  NOR2xp33_ASAP7_75t_R U599 ( .A(n546), .B(n547), .Y(n548) );
  HAxp5_ASAP7_75t_R U600 ( .A(n541), .B(n540), .SN(n600) );
  NAND2xp33_ASAP7_75t_R U601 ( .A(n542), .B(n543), .Y(n602) );
  NOR2xp33_ASAP7_75t_R U602 ( .A(n600), .B(n602), .Y(n545) );
  NAND2xp33_ASAP7_75t_R U603 ( .A(n543), .B(n613), .Y(n601) );
  NOR2xp33_ASAP7_75t_R U604 ( .A(n600), .B(n601), .Y(n544) );
  NOR2xp33_ASAP7_75t_R U605 ( .A(n545), .B(n544), .Y(n612) );
  HAxp5_ASAP7_75t_R U606 ( .A(n547), .B(n546), .SN(n611) );
  NOR2xp33_ASAP7_75t_R U607 ( .A(n612), .B(n611), .Y(n610) );
  NOR2xp33_ASAP7_75t_R U608 ( .A(n548), .B(n610), .Y(n592) );
  INVxp33_ASAP7_75t_R U609 ( .A(n549), .Y(n552) );
  INVxp33_ASAP7_75t_R U610 ( .A(n550), .Y(n551) );
  HAxp5_ASAP7_75t_R U611 ( .A(n552), .B(n551), .SN(n591) );
  NOR2xp33_ASAP7_75t_R U612 ( .A(n592), .B(n591), .Y(n590) );
  NOR2xp33_ASAP7_75t_R U613 ( .A(n553), .B(n590), .Y(n609) );
  INVxp33_ASAP7_75t_R U614 ( .A(n554), .Y(n557) );
  INVxp33_ASAP7_75t_R U615 ( .A(n555), .Y(n556) );
  HAxp5_ASAP7_75t_R U616 ( .A(n557), .B(n556), .SN(n608) );
  NOR2xp33_ASAP7_75t_R U617 ( .A(n609), .B(n608), .Y(n607) );
  NOR2xp33_ASAP7_75t_R U618 ( .A(n558), .B(n607), .Y(n598) );
  HAxp5_ASAP7_75t_R U619 ( .A(n560), .B(n559), .SN(n597) );
  NOR2xp33_ASAP7_75t_R U620 ( .A(n598), .B(n597), .Y(n596) );
  NOR2xp33_ASAP7_75t_R U621 ( .A(n572), .B(n596), .Y(n589) );
  XOR2xp5_ASAP7_75t_R U622 ( .A(n562), .B(n561), .Y(n575) );
  INVxp33_ASAP7_75t_R U623 ( .A(n575), .Y(n588) );
  NOR2xp33_ASAP7_75t_R U624 ( .A(n589), .B(n588), .Y(n587) );
  NOR2xp33_ASAP7_75t_R U625 ( .A(n571), .B(n587), .Y(n595) );
  HAxp5_ASAP7_75t_R U626 ( .A(n564), .B(n563), .SN(n594) );
  NOR2xp33_ASAP7_75t_R U627 ( .A(n595), .B(n594), .Y(n593) );
  OAI31xp33_ASAP7_75t_R U628 ( .A1(n582), .A2(n580), .A3(n593), .B(n565), .Y(
        n333) );
  NAND2xp33_ASAP7_75t_R U629 ( .A(w_reg[7]), .B(in_reg[7]), .Y(n569) );
  O2A1O1Ixp33_ASAP7_75t_R U630 ( .A1(n568), .A2(n567), .B(n566), .C(n569), .Y(
        n584) );
  AOI21xp33_ASAP7_75t_R U631 ( .A1(n569), .A2(n568), .B(n584), .Y(n585) );
  INVxp33_ASAP7_75t_R U632 ( .A(n594), .Y(n570) );
  A2O1A1Ixp33_ASAP7_75t_R U633 ( .A1(n575), .A2(n572), .B(n571), .C(n570), .Y(
        n573) );
  INVxp33_ASAP7_75t_R U634 ( .A(n573), .Y(n581) );
  INVxp33_ASAP7_75t_R U635 ( .A(n574), .Y(n577) );
  NAND3xp33_ASAP7_75t_R U636 ( .A(n580), .B(n575), .C(n596), .Y(n576) );
  O2A1O1Ixp33_ASAP7_75t_R U637 ( .A1(n582), .A2(n581), .B(n580), .C(n579), .Y(
        n606) );
  HAxp5_ASAP7_75t_R U638 ( .A(n586), .B(n585), .SN(n604) );
  AOI211xp5_ASAP7_75t_R U639 ( .A1(n586), .A2(n585), .B(n584), .C(n583), .Y(
        n337) );
  AO21x1_ASAP7_75t_R U640 ( .A1(n589), .A2(n588), .B(n587), .Y(n336) );
  AO21x1_ASAP7_75t_R U641 ( .A1(n592), .A2(n591), .B(n590), .Y(n334) );
  AO21x1_ASAP7_75t_R U642 ( .A1(n595), .A2(n594), .B(n593), .Y(n332) );
  AO21x1_ASAP7_75t_R U643 ( .A1(n598), .A2(n597), .B(n596), .Y(n331) );
  NAND3xp33_ASAP7_75t_R U644 ( .A(n602), .B(n600), .C(n601), .Y(n599) );
  A2O1A1Ixp33_ASAP7_75t_R U645 ( .A1(n602), .A2(n601), .B(n600), .C(n599), .Y(
        n330) );
  NAND3xp33_ASAP7_75t_R U646 ( .A(n604), .B(n605), .C(n606), .Y(n603) );
  A2O1A1Ixp33_ASAP7_75t_R U647 ( .A1(n606), .A2(n605), .B(n604), .C(n603), .Y(
        n328) );
  AO21x1_ASAP7_75t_R U648 ( .A1(n609), .A2(n608), .B(n607), .Y(n311) );
  AO21x1_ASAP7_75t_R U649 ( .A1(n612), .A2(n611), .B(n610), .Y(n310) );
  AO21x1_ASAP7_75t_R U650 ( .A1(n615), .A2(n614), .B(n613), .Y(n309) );
  AO21x1_ASAP7_75t_R U651 ( .A1(n618), .A2(n617), .B(n616), .Y(n308) );
  AND2x2_ASAP7_75t_R U652 ( .A(w_reg[1]), .B(in_reg[0]), .Y(n619) );
  A2O1A1Ixp33_ASAP7_75t_R U653 ( .A1(w_reg[0]), .A2(in_reg[1]), .B(n619), .C(
        n618), .Y(n307) );
endmodule

